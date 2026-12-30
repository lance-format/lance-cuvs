// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::cast::AsArray;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{FixedSizeListArray, Float32Array};
use arrow_schema::DataType;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use std::borrow::Cow;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Mutex, OnceLock, mpsc};

use cuvs_sys::cudaStream_t;

type CudaEventHandle = *mut c_void;
type CudaError = i32;
type CudaMemcpyKind = i32;
const CUDA_SUCCESS: CudaError = 0;
/// `cudaMemcpyDefault` in the CUDA runtime enum.
const CUDA_MEMCPY_DEFAULT: CudaMemcpyKind = 4;

#[link(name = "cudart")]
unsafe extern "C" {
    fn cudaGetDevice(device: *mut i32) -> CudaError;
    fn cudaSetDevice(device: i32) -> CudaError;
    fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> CudaError;
    fn cudaFreeHost(ptr: *mut c_void) -> CudaError;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: CudaMemcpyKind,
        stream: cudaStream_t,
    ) -> CudaError;
    fn cudaMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: CudaMemcpyKind,
        stream: cudaStream_t,
    ) -> CudaError;
    fn cudaStreamCreateWithFlags(stream: *mut cudaStream_t, flags: u32) -> CudaError;
    fn cudaStreamDestroy(stream: cudaStream_t) -> CudaError;
    fn cudaStreamSynchronize(stream: cudaStream_t) -> CudaError;
    fn cudaStreamWaitEvent(stream: cudaStream_t, event: CudaEventHandle, flags: u32) -> CudaError;
    fn cudaEventCreateWithFlags(event: *mut CudaEventHandle, flags: u32) -> CudaError;
    fn cudaEventDestroy(event: CudaEventHandle) -> CudaError;
    fn cudaEventRecord(event: CudaEventHandle, stream: cudaStream_t) -> CudaError;
    fn cudaEventSynchronize(event: CudaEventHandle) -> CudaError;
}

/// Owns a `cuvsResources_t`. cuVS's Rust `Resources` keeps the raw handle
/// crate-private, and this backend calls the C API directly.
pub(crate) struct Resources {
    handle: cuvs_sys::cuvsResources_t,
}

impl Resources {
    pub(crate) fn new() -> Result<Self> {
        let mut handle: cuvs_sys::cuvsResources_t = 0;
        check_cuvs(
            unsafe { cuvs_sys::cuvsResourcesCreate(&mut handle) },
            "create cuVS resources",
        )?;
        Ok(Self { handle })
    }

    pub(crate) fn raw(&self) -> cuvs_sys::cuvsResources_t {
        self.handle
    }

    pub(crate) fn set_cuda_stream(&self, stream: cudaStream_t) -> Result<()> {
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamSet(self.handle, stream) },
            "set cuVS CUDA stream",
        )
    }

    pub(crate) fn get_cuda_stream(&self) -> Result<cudaStream_t> {
        let mut stream = ptr::null_mut();
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamGet(self.handle, &mut stream) },
            "get cuVS CUDA stream",
        )?;
        Ok(stream)
    }

    pub(crate) fn sync_stream(&self) -> Result<()> {
        check_cuvs(
            unsafe { cuvs_sys::cuvsStreamSync(self.handle) },
            "synchronize cuVS CUDA stream",
        )
    }
}

impl Drop for Resources {
    fn drop(&mut self) {
        let _ = unsafe { cuvs_sys::cuvsResourcesDestroy(self.handle) };
    }
}

/// Log the loaded cuVS `x.y.z` and the checkout this backend was compiled
/// against. `cuvsVersionGet` cannot tell two commits of one release apart, so
/// the checkout revision is included. A major.minor mismatch is a warning.
pub(crate) fn log_cuvs_build_identity() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let pinned_rev = env!("LANCE_CUVS_PINNED_REV");
        let pinned_version = env!("LANCE_CUVS_PINNED_VERSION");
        let mut major = 0u16;
        let mut minor = 0u16;
        let mut patch = 0u16;
        let status = unsafe { cuvs_sys::cuvsVersionGet(&mut major, &mut minor, &mut patch) };
        if status != cuvs_sys::cuvsError_t::CUVS_SUCCESS {
            log::warn!(
                "cuVS version query failed ({status:?}); experimental backend checkout {pinned_rev} declares {pinned_version}"
            );
            return;
        }
        log::info!(
            "cuVS library {major}.{minor}.{patch}; experimental backend checkout {pinned_rev} (cuvs-sys {pinned_version})"
        );
        let Some((expect_major, expect_minor)) = major_minor(pinned_version) else {
            log::warn!(
                "experimental backend checkout {pinned_rev} has unreadable version {pinned_version:?}"
            );
            return;
        };
        if major != expect_major || minor != expect_minor {
            log::warn!(
                "cuVS library {major}.{minor} does not match the experimental checkout's {expect_major}.{expect_minor}; rebuild against that checkout"
            );
        }
    });
}

fn major_minor(version: &str) -> Option<(u16, u16)> {
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    Some((major, minor))
}

pub(crate) fn current_device() -> Result<i32> {
    let mut device = 0;
    check_cuda(
        unsafe { cudaGetDevice(&mut device) },
        "get current CUDA device",
    )?;
    Ok(device)
}

pub(crate) struct DeviceGuard {
    previous: Option<i32>,
    _thread: PhantomData<*mut ()>,
}

impl DeviceGuard {
    pub(crate) fn select(device: i32) -> Result<Self> {
        let previous = current_device()?;
        let previous = if previous == device {
            None
        } else {
            check_cuda(unsafe { cudaSetDevice(device) }, "select CUDA device")?;
            Some(previous)
        };
        Ok(Self {
            previous,
            _thread: PhantomData,
        })
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if let Some(device) = self.previous {
            let _ = unsafe { cudaSetDevice(device) };
        }
    }
}

pub(crate) struct CuvsIvfPqIndex {
    pub(crate) raw: cuvs_sys::cuvsIvfPqIndex_t,
    device: i32,
}

impl CuvsIvfPqIndex {
    pub(crate) fn try_new(device: i32) -> Result<Self> {
        let mut raw = ptr::null_mut();
        check_cuvs(
            unsafe { cuvs_sys::cuvsIvfPqIndexCreate(&mut raw) },
            "create IVF_PQ index",
        )?;
        Ok(Self { raw, device })
    }
}

impl Drop for CuvsIvfPqIndex {
    fn drop(&mut self) {
        if let Ok(_device) = DeviceGuard::select(self.device) {
            let _ = unsafe { cuvs_sys::cuvsIvfPqIndexDestroy(self.raw) };
        }
    }
}

pub(crate) struct HostTensorView {
    _shape: Vec<i64>,
    tensor: cuvs_sys::DLManagedTensor,
}

impl HostTensorView {
    pub(crate) fn try_new<T: DlElement>(shape: &[usize], data: *mut c_void) -> Self {
        let shape = shape.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
        let tensor = cuvs_sys::DLManagedTensor {
            dl_tensor: cuvs_sys::DLTensor {
                data,
                device: cuvs_sys::DLDevice {
                    device_type: cuvs_sys::DLDeviceType::kDLCPU,
                    device_id: 0,
                },
                ndim: shape.len() as i32,
                dtype: T::dl_dtype(),
                shape: shape.as_ptr() as *mut i64,
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
        };
        Self {
            _shape: shape,
            tensor,
        }
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut cuvs_sys::DLManagedTensor {
        &mut self.tensor
    }

    pub(crate) fn tensor(&self) -> &cuvs_sys::DLManagedTensor {
        &self.tensor
    }
}

impl Drop for HostTensorView {
    fn drop(&mut self) {
        // cuVS owns the shape and strides of exported tensors. Its deleter
        // releases that metadata while the index still owns the device data.
        if let Some(deleter) = self.tensor.deleter {
            unsafe { deleter(&mut self.tensor) };
        }
    }
}

pub(crate) trait DlElement: Copy + Default {
    fn dl_dtype() -> cuvs_sys::DLDataType;
}

impl DlElement for f32 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLFloat as u8,
            bits: 32,
            lanes: 1,
        }
    }
}

impl DlElement for u8 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLUInt as u8,
            bits: 8,
            lanes: 1,
        }
    }
}

impl DlElement for u32 {
    fn dl_dtype() -> cuvs_sys::DLDataType {
        cuvs_sys::DLDataType {
            code: cuvs_sys::DLDataTypeCode::kDLUInt as u8,
            bits: 32,
            lanes: 1,
        }
    }
}

fn tensor_bytes<T>(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(size_of::<T>(), |bytes, &dim| bytes.checked_mul(dim))
        .ok_or_else(|| Error::invalid_input("device tensor byte size exceeds usize"))
}

pub(crate) struct DeviceTensor<T: DlElement> {
    shape: Vec<i64>,
    tensor: cuvs_sys::DLManagedTensor,
    capacity_bytes: usize,
    current_bytes: usize,
    resources: cuvs_sys::cuvsResources_t,
    _marker: PhantomData<T>,
}

impl<T: DlElement> DeviceTensor<T> {
    pub(crate) fn try_new(resources: &Resources, device: i32, shape: &[usize]) -> Result<Self> {
        let capacity_bytes = tensor_bytes::<T>(shape)?;
        let mut data = ptr::null_mut();
        check_cuvs(
            unsafe { cuvs_sys::cuvsRMMAlloc(resources.raw(), &mut data, capacity_bytes) },
            "allocate device tensor",
        )?;
        let shape = shape.iter().map(|dim| *dim as i64).collect::<Vec<_>>();
        let tensor = cuvs_sys::DLManagedTensor {
            dl_tensor: cuvs_sys::DLTensor {
                data,
                device: cuvs_sys::DLDevice {
                    device_type: cuvs_sys::DLDeviceType::kDLCUDA,
                    device_id: device,
                },
                ndim: shape.len() as i32,
                dtype: T::dl_dtype(),
                shape: shape.as_ptr() as *mut i64,
                strides: ptr::null_mut(),
                byte_offset: 0,
            },
            manager_ctx: ptr::null_mut(),
            deleter: None,
        };
        Ok(Self {
            shape,
            tensor,
            capacity_bytes,
            current_bytes: capacity_bytes,
            resources: resources.raw(),
            _marker: PhantomData,
        })
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut cuvs_sys::DLManagedTensor {
        &mut self.tensor
    }

    pub(crate) fn set_shape(&mut self, shape: &[usize]) -> Result<()> {
        let bytes = tensor_bytes::<T>(shape)?;
        if shape.len() != self.shape.len() || bytes > self.capacity_bytes {
            return Err(Error::invalid_input(format!(
                "cuVS batch shape {shape:?} exceeds transform slot capacity"
            )));
        }
        for (dst, src) in self.shape.iter_mut().zip(shape) {
            *dst = *src as i64;
        }
        self.current_bytes = bytes;
        Ok(())
    }

    pub(crate) fn copy_from_host_async(&mut self, stream: cudaStream_t, src: &[T]) -> Result<()> {
        if size_of_val(src) != self.current_bytes {
            return Err(Error::io("cuVS input does not match device tensor shape"));
        }
        check_cuda(
            unsafe {
                cudaMemcpyAsync(
                    self.tensor.dl_tensor.data,
                    src.as_ptr().cast(),
                    self.current_bytes,
                    CUDA_MEMCPY_DEFAULT,
                    stream,
                )
            },
            "copy host tensor to device",
        )
    }

    pub(crate) fn copy_to_host_async(&self, stream: cudaStream_t, dst: &mut [T]) -> Result<()> {
        if size_of_val(dst) != self.current_bytes {
            return Err(Error::io("cuVS output does not match device tensor shape"));
        }
        check_cuda(
            unsafe {
                cudaMemcpyAsync(
                    dst.as_mut_ptr().cast(),
                    self.tensor.dl_tensor.data,
                    self.current_bytes,
                    CUDA_MEMCPY_DEFAULT,
                    stream,
                )
            },
            "copy device tensor to host",
        )
    }
}

impl<T: DlElement> Drop for DeviceTensor<T> {
    fn drop(&mut self) {
        let _ = unsafe {
            cuvs_sys::cuvsRMMFree(
                self.resources,
                self.tensor.dl_tensor.data,
                self.capacity_bytes,
            )
        };
    }
}

pub(crate) struct PinnedHostBuffer<T> {
    ptr: *mut T,
    len: usize,
}

impl<T: DlElement> PinnedHostBuffer<T> {
    pub(crate) fn try_new(len: usize) -> Result<Self> {
        let bytes = tensor_bytes::<T>(&[len])?;
        let mut raw = ptr::null_mut();
        check_cuda(
            unsafe { cudaMallocHost(&mut raw, bytes) },
            "allocate pinned host buffer",
        )?;
        let ptr = raw.cast::<T>();
        // Initialize the allocation before creating typed slices.
        for offset in 0..len {
            unsafe { ptr.add(offset).write(T::default()) };
        }
        Ok(Self { ptr, len })
    }

    fn check_len(&self, len: usize) -> Result<()> {
        if len <= self.len {
            Ok(())
        } else {
            Err(Error::io("cuVS output exceeds pinned host buffer capacity"))
        }
    }

    pub(crate) fn prefix(&self, len: usize) -> Result<&[T]> {
        self.check_len(len)?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr, len) })
    }

    pub(crate) fn prefix_mut(&mut self, len: usize) -> Result<&mut [T]> {
        self.check_len(len)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr, len) })
    }
}

impl<T> Drop for PinnedHostBuffer<T> {
    fn drop(&mut self) {
        let _ = unsafe { cudaFreeHost(self.ptr.cast()) };
    }
}

pub(crate) struct CudaStream {
    raw: cudaStream_t,
    device: i32,
}

impl CudaStream {
    pub(crate) fn try_new(device: i32) -> Result<Self> {
        const CUDA_STREAM_NON_BLOCKING: u32 = 1;
        let mut raw = ptr::null_mut();
        check_cuda(
            unsafe { cudaStreamCreateWithFlags(&mut raw, CUDA_STREAM_NON_BLOCKING) },
            "create CUDA stream",
        )?;
        Ok(Self { raw, device })
    }

    pub(crate) fn raw(&self) -> cudaStream_t {
        self.raw
    }
    pub(crate) fn device(&self) -> i32 {
        self.device
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        check_cuda(
            unsafe { cudaStreamSynchronize(self.raw) },
            "synchronize CUDA stream",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = unsafe { cudaStreamDestroy(self.raw) };
    }
}

pub(crate) struct CudaEvent {
    raw: CudaEventHandle,
}

impl CudaEvent {
    pub(crate) fn try_new() -> Result<Self> {
        const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
        let mut raw = ptr::null_mut();
        check_cuda(
            unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) },
            "create CUDA event",
        )?;
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: cudaStream_t) -> Result<()> {
        check_cuda(
            unsafe { cudaEventRecord(self.raw, stream) },
            "record CUDA event",
        )
    }

    pub(crate) fn make_stream_wait(&self, stream: cudaStream_t) -> Result<()> {
        check_cuda(
            unsafe { cudaStreamWaitEvent(stream, self.raw, 0) },
            "order CUDA streams",
        )
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        check_cuda(
            unsafe { cudaEventSynchronize(self.raw) },
            "synchronize CUDA event",
        )
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = unsafe { cudaEventDestroy(self.raw) };
    }
}

pub(crate) fn check_cuvs(status: cuvs_sys::cuvsError_t, context: &str) -> Result<()> {
    if status == cuvs_sys::cuvsError_t::CUVS_SUCCESS {
        return Ok(());
    }
    let message = unsafe {
        let text = cuvs_sys::cuvsGetLastErrorText();
        if text.is_null() {
            format!("{status:?}")
        } else {
            format!("{status:?}: {}", CStr::from_ptr(text).to_string_lossy())
        }
    };
    Err(Error::io(format!("cuVS failed to {context}: {message}")))
}

fn check_cuda(status: CudaError, context: &str) -> Result<()> {
    if status == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::io(format!("CUDA failed to {context}: {status:?}")))
    }
}

fn parse_pool_config(config: &str) -> std::result::Result<(i32, i32), String> {
    let (initial, max) = config.split_once(',').unwrap_or((config, config));
    let parse = |value: &str| {
        value
            .trim()
            .parse::<i32>()
            .ok()
            .filter(|p| (0..=100).contains(p))
    };
    match (parse(initial), parse(max)) {
        (Some(initial), Some(max)) if max > 0 && initial <= max => Ok((initial, max)),
        _ => Err(format!(
            "invalid LANCE_CUVS_RMM_POOL '{config}': expected a percentage or initial,max percentages with 0 <= initial <= max <= 100 and max > 0"
        )),
    }
}

pub(crate) fn enable_rmm_pool_from_env(device: i32) -> Result<()> {
    static CONFIG: OnceLock<Option<std::result::Result<(i32, i32), String>>> = OnceLock::new();
    static DEVICES: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let Some(config) = CONFIG.get_or_init(|| {
        std::env::var("LANCE_CUVS_RMM_POOL")
            .ok()
            .map(|value| parse_pool_config(&value))
    }) else {
        return Ok(());
    };
    let (initial, max) = *config
        .as_ref()
        .map_err(|message| Error::invalid_input(message.clone()))?;
    let mut devices = DEVICES
        .lock()
        .map_err(|_| Error::io("cuVS RMM initialization lock poisoned"))?;
    if devices.contains(&device) {
        return Ok(());
    }
    let (ready, result) = mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name(format!("cuvs-rmm-device-{device}"))
        .spawn(move || {
            let configured = DeviceGuard::select(device).and_then(|_device| {
                check_cuvs(
                    unsafe { cuvs_sys::cuvsRMMPoolMemoryResourceEnable(initial, max, false) },
                    "enable RMM pool memory resource",
                )
            });
            let enabled = configured.is_ok();
            let _ = ready.send(configured);
            // cuVS installs the pool per device but owns it in thread-local storage.
            // Keep its owner alive even if the thread that requested training exits.
            if enabled {
                loop {
                    std::thread::park();
                }
            }
        })
        .map_err(|error| Error::io(format!("could not start cuVS RMM pool thread: {error}")))?;
    result
        .recv()
        .map_err(|error| Error::io(format!("cuVS RMM pool initialization failed: {error}")))??;
    devices.push(device);
    Ok(())
}

fn cuvs_distance_type(metric_type: DistanceType) -> Result<cuvs_sys::cuvsDistanceType> {
    match metric_type {
        DistanceType::L2 => Ok(cuvs_sys::cuvsDistanceType::L2Expanded),
        DistanceType::Cosine => Ok(cuvs_sys::cuvsDistanceType::CosineExpanded),
        DistanceType::Dot => Ok(cuvs_sys::cuvsDistanceType::InnerProduct),
        other => Err(Error::not_supported(format!(
            "cuVS IVF_PQ does not support metric {other:?}"
        ))),
    }
}

pub(crate) fn create_index_params(
    metric_type: DistanceType,
    num_partitions: usize,
    num_sub_vectors: usize,
    sample_rate: usize,
    max_iters: usize,
    num_bits: usize,
) -> Result<cuvs_sys::cuvsIvfPqIndexParams_t> {
    let metric = cuvs_distance_type(metric_type)?;
    let mut params = ptr::null_mut();
    check_cuvs(
        unsafe { cuvs_sys::cuvsIvfPqIndexParamsCreate(&mut params) },
        "allocate IVF_PQ index params",
    )?;
    unsafe {
        (*params).metric = metric;
        (*params).metric_arg = 0.0;
        (*params).add_data_on_build = false;
        (*params).n_lists = num_partitions as u32;
        (*params).kmeans_n_iters = max_iters as u32;
        (*params).kmeans_trainset_fraction = 1.0;
        (*params).pq_bits = num_bits as u32;
        (*params).pq_dim = num_sub_vectors as u32;
        (*params).codebook_kind =
            cuvs_sys::cuvsIvfPqCodebookGen::CUVS_IVF_PQ_CODEBOOK_GEN_PER_SUBSPACE;
        (*params).force_random_rotation = false;
        (*params).conservative_memory_allocation = false;
        (*params).max_train_points_per_pq_code = sample_rate as u32;
        (*params).codes_layout = cuvs_sys::cuvsIvfPqListLayout::CUVS_IVF_PQ_LIST_LAYOUT_FLAT;
    }
    Ok(params)
}

pub(crate) fn destroy_index_params(params: cuvs_sys::cuvsIvfPqIndexParams_t) {
    let _ = unsafe { cuvs_sys::cuvsIvfPqIndexParamsDestroy(params) };
}

pub(crate) fn make_tensor_view() -> HostTensorView {
    HostTensorView::try_new::<f32>(&[], ptr::null_mut())
}

fn tensor_shape<const D: usize>(tensor: &cuvs_sys::DLTensor) -> Result<[usize; D]> {
    if tensor.ndim != D as i32 {
        return Err(Error::io(format!(
            "expected a {D}D cuVS tensor, got {} dimensions",
            tensor.ndim
        )));
    }
    Ok(std::array::from_fn(|axis| unsafe {
        *tensor.shape.add(axis) as usize
    }))
}

pub(crate) fn copy_tensor_to_host_f32_2d(
    resources: &Resources,
    tensor: &cuvs_sys::DLManagedTensor,
) -> Result<(Vec<f32>, [usize; 2])> {
    let tensor = &tensor.dl_tensor;
    let [rows, cols] = tensor_shape(tensor)?;
    // cuVS returns a view into centers whose underlying rows may be padded.
    let row_stride = if tensor.strides.is_null() {
        cols
    } else {
        let row_stride = unsafe { *tensor.strides };
        let col_stride = unsafe { *tensor.strides.add(1) };
        if row_stride < cols as i64 || col_stride != 1 {
            return Err(Error::not_supported(format!(
                "unsupported cuVS center strides: {row_stride}, {col_stride}"
            )));
        }
        row_stride as usize
    };
    let mut values = vec![0.0f32; rows * cols];
    let stream = resources.get_cuda_stream()?;
    let data = unsafe { tensor.data.cast::<u8>().add(tensor.byte_offset as usize) };
    let row_bytes = cols * size_of::<f32>();
    check_cuda(
        unsafe {
            cudaMemcpy2DAsync(
                values.as_mut_ptr().cast(),
                row_bytes,
                data.cast(),
                row_stride * size_of::<f32>(),
                row_bytes,
                rows,
                CUDA_MEMCPY_DEFAULT,
                stream,
            )
        },
        "copy cuVS centers to host",
    )?;
    resources.sync_stream()?;
    Ok((values, [rows, cols]))
}

pub(crate) fn copy_tensor_to_host_f32_3d(
    resources: &Resources,
    tensor: &cuvs_sys::DLManagedTensor,
) -> Result<(Vec<f32>, [usize; 3])> {
    let tensor = &tensor.dl_tensor;
    let shape: [usize; 3] = tensor_shape(tensor)?;
    if !tensor.strides.is_null() {
        let strides = unsafe { std::slice::from_raw_parts(tensor.strides, shape.len()) };
        if strides != [(shape[1] * shape[2]) as i64, shape[2] as i64, 1] {
            return Err(Error::not_supported(format!(
                "unsupported cuVS PQ center strides: {strides:?}"
            )));
        }
    }
    let mut values = vec![0.0f32; shape.iter().product()];
    let stream = resources.get_cuda_stream()?;
    let data = unsafe { tensor.data.cast::<u8>().add(tensor.byte_offset as usize) };
    check_cuda(
        unsafe {
            cudaMemcpyAsync(
                values.as_mut_ptr().cast(),
                data.cast(),
                size_of_val(values.as_slice()),
                CUDA_MEMCPY_DEFAULT,
                stream,
            )
        },
        "copy cuVS PQ centers to host",
    )?;
    resources.sync_stream()?;
    Ok((values, shape))
}

pub(crate) fn matrix_from_vectors(vectors: &FixedSizeListArray) -> Result<Cow<'_, [f32]>> {
    let values = vectors.values();
    match vectors.value_type() {
        DataType::Float32 => Ok(Cow::Borrowed(values.as_primitive::<Float32Type>().values())),
        DataType::Float16 => Ok(Cow::Owned(
            values
                .as_primitive::<Float16Type>()
                .values()
                .iter()
                .map(|value| value.to_f32())
                .collect(),
        )),
        DataType::Float64 => Ok(Cow::Owned(
            values
                .as_primitive::<Float64Type>()
                .values()
                .iter()
                .map(|value| *value as f32)
                .collect(),
        )),
        other => Err(Error::not_supported(format!(
            "cuVS IVF_PQ currently supports float16/float32/float64 vectors, got {other}"
        ))),
    }
}

pub(crate) fn ivf_centroids_from_host(
    values: Vec<f32>,
    shape: [usize; 2],
) -> Result<FixedSizeListArray> {
    Ok(FixedSizeListArray::try_new_from_values(
        Float32Array::from(values),
        shape[1] as i32,
    )?)
}

pub(crate) fn pq_codebook_from_host(
    values: Vec<f32>,
    shape: [usize; 3],
    num_sub_vectors: usize,
    dimension: usize,
    num_bits: usize,
) -> Result<FixedSizeListArray> {
    let pq_book_size = 1usize << num_bits;
    let subvector_dim = dimension / num_sub_vectors;
    let expected = [num_sub_vectors, subvector_dim, pq_book_size];
    if shape != expected {
        return Err(Error::io(format!(
            "cuVS returned incompatible PQ codebook shape: expected {expected:?}, got {shape:?}"
        )));
    }
    // Lance expects a contiguous vector for each (subspace, code) pair.
    let mut flattened = Vec::with_capacity(values.len());
    for subspace in values.chunks_exact(subvector_dim * pq_book_size) {
        for code in 0..pq_book_size {
            for component in subspace.chunks_exact(pq_book_size) {
                flattened.push(component[code]);
            }
        }
    }
    Ok(FixedSizeListArray::try_new_from_values(
        Float32Array::from(flattened),
        subvector_dim as i32,
    )?)
}
