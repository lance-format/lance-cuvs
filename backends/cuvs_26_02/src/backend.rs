// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::cuda::{
    CudaEvent, CudaStream, CuvsIvfPqIndex, DeviceGuard, DeviceTensor, HostTensorView,
    PinnedHostBuffer, check_cuvs, copy_tensor_to_host_f32_2d, copy_tensor_to_host_f32_3d,
    create_index_params, current_device, destroy_index_params, enable_rmm_pool_from_env,
    ivf_centroids_from_host, make_tensor_view, matrix_from_vectors, pq_codebook_from_host,
};
use arrow::compute::filter;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, UInt8Array, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use cuvs::Resources;
use futures::{FutureExt, StreamExt, TryStreamExt, future::LocalBoxFuture, stream};
use lance::dataset::Dataset;
use lance::index::vector::PartitionArtifactBuilder;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::{Error, ROW_ID, Result};
use lance_index::vector::utils::is_finite;
use lance_index::vector::{PART_ID_COLUMN, PQ_CODE_COLUMN};
use lance_linalg::distance::DistanceType;
use std::borrow::Cow;
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::task::AbortOnDropHandle;

const TRAINING_SAMPLE_CHUNK_ROWS: usize = 8 * 1024;
const TRAINING_SAMPLE_READAHEAD: usize = 16;
const SCAN_BATCH_READAHEAD: usize = 8;
const SCAN_WINDOW_BYTES: usize = 8 * 1024 * 1024 * 1024;
// A slot can be staging H2D, transforming, or draining completed D2H.
const TRANSFORM_SLOTS: usize = 3;

/// A trained cuVS IVF_PQ model that can be reused for artifact builds.
///
/// The Arrow centroids and codebook can be passed to Lance finalization.
pub struct TrainedIvfPqIndex {
    // Keep the compute stream alive until after the cuVS index and resources.
    index: CuvsIvfPqIndex,
    resources: Resources,
    compute_stream: CudaStream,
    num_partitions: usize,
    dimension: usize,
    pub(crate) num_sub_vectors: usize,
    num_bits: usize,
    metric_type: DistanceType,
    ivf_centroids: FixedSizeListArray,
    pq_codebook: FixedSizeListArray,
}

impl TrainedIvfPqIndex {
    /// Return IVF centroids as a fixed-size list Arrow array.
    pub fn ivf_centroids(&self) -> &FixedSizeListArray {
        &self.ivf_centroids
    }

    /// Return the PQ codebook as a fixed-size list Arrow array.
    pub fn pq_codebook(&self) -> &FixedSizeListArray {
        &self.pq_codebook
    }

    /// Return the number of trained IVF partitions.
    pub fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    /// Return the encoded PQ byte width, which equals the number of subvectors.
    pub fn pq_code_width(&self) -> usize {
        self.num_sub_vectors
    }

    /// Return the distance metric used during training.
    pub fn metric_type(&self) -> DistanceType {
        self.metric_type
    }

    /// Return the number of bits used per PQ code.
    pub fn num_bits(&self) -> usize {
        self.num_bits
    }
}

/// Parameters for training and artifact generation. Lance owns index finalization.
#[derive(Clone)]
pub struct VectorIndexBuildParams {
    pub column: String,
    pub kind: VectorIndexKind,
    pub artifact_uri: String,
    pub batch_size: usize,
    pub filter_nan: bool,
    /// Rows staged per bucket before the artifact writer flushes. `None` keeps
    /// the artifact writer's default. Larger values give the merge fewer, larger
    /// ranges to read, at the cost of staging memory.
    pub bucket_buffer_rows: Option<NonZeroUsize>,
}

/// Supported vector index kinds.
#[derive(Clone)]
pub enum VectorIndexKind {
    /// Build an IVF_PQ artifact with cuVS.
    IvfPq(IvfPqBuildParams),
}

/// Build parameters for a cuVS IVF_PQ job.
#[derive(Clone)]
pub struct IvfPqBuildParams {
    pub num_partitions: usize,
    pub metric_type: DistanceType,
    pub num_sub_vectors: usize,
    pub sample_rate: usize,
    pub max_iters: usize,
    pub num_bits: usize,
}

/// Backend output that callers can pass to Lance finalization.
pub enum VectorIndexBuildOutput {
    /// A partition-local artifact and the Arrow model used to build it.
    PartitionArtifact(PartitionArtifactBuildOutput),
}

impl VectorIndexBuildOutput {
    /// Return the output artifact URI.
    pub fn artifact_uri(&self) -> &str {
        match self {
            Self::PartitionArtifact(output) => &output.artifact_uri,
        }
    }

    /// Return the artifact file list relative to the artifact root.
    pub fn files(&self) -> &[String] {
        match self {
            Self::PartitionArtifact(output) => &output.files,
        }
    }

    /// Return trained IVF centroids.
    pub fn ivf_centroids(&self) -> &FixedSizeListArray {
        match self {
            Self::PartitionArtifact(output) => &output.ivf_centroids,
        }
    }

    /// Return the trained PQ codebook.
    pub fn pq_codebook(&self) -> &FixedSizeListArray {
        match self {
            Self::PartitionArtifact(output) => &output.pq_codebook,
        }
    }
}

/// Result of building a partition-local artifact.
pub struct PartitionArtifactBuildOutput {
    pub(crate) artifact_uri: String,
    pub(crate) files: Vec<String>,
    pub(crate) ivf_centroids: FixedSizeListArray,
    pub(crate) pq_codebook: FixedSizeListArray,
}

/// Minimal backend interface for vector build providers.
pub trait VectorBuildBackend {
    /// Execute a backend build request and return a Lance-consumable output.
    fn build<'a>(
        &'a self,
        dataset: &'a Dataset,
        params: VectorIndexBuildParams,
    ) -> LocalBoxFuture<'a, Result<VectorIndexBuildOutput>>;
}

/// cuVS implementation of [`VectorBuildBackend`].
pub struct CuvsVectorBuildBackend;

impl VectorBuildBackend for CuvsVectorBuildBackend {
    fn build<'a>(
        &'a self,
        dataset: &'a Dataset,
        params: VectorIndexBuildParams,
    ) -> LocalBoxFuture<'a, Result<VectorIndexBuildOutput>> {
        async move {
            let VectorIndexKind::IvfPq(build_params) = params.kind;
            let trained = train_ivf_pq(
                dataset,
                &params.column,
                build_params.num_partitions,
                build_params.metric_type,
                build_params.num_sub_vectors,
                build_params.sample_rate,
                build_params.max_iters,
                build_params.num_bits,
                params.filter_nan,
            )
            .await?;
            let files = assign_ivf_pq_to_artifact(
                dataset,
                &params.column,
                &trained,
                &params.artifact_uri,
                params.batch_size,
                params.filter_nan,
                None,
                params.bucket_buffer_rows,
            )
            .await?;
            Ok(VectorIndexBuildOutput::PartitionArtifact(
                PartitionArtifactBuildOutput {
                    artifact_uri: params.artifact_uri,
                    files,
                    ivf_centroids: trained.ivf_centroids.clone(),
                    pq_codebook: trained.pq_codebook.clone(),
                },
            ))
        }
        .boxed_local()
    }
}

fn vector_dimension(dataset: &Dataset, column: &str) -> Result<usize> {
    let field = dataset.schema().field(column).ok_or_else(|| {
        Error::invalid_input(format!(
            "column '{column}' does not exist in dataset schema"
        ))
    })?;
    match field.data_type() {
        DataType::FixedSizeList(values, dim) if dim > 0 && values.data_type().is_floating() => {
            Ok(dim as usize)
        }
        other => Err(Error::not_supported(format!(
            "cuVS IVF_PQ requires a fixed-size list of floating-point values, got {other}"
        ))),
    }
}

fn vector_column(batch: &RecordBatch, column: &str) -> Result<FixedSizeListArray> {
    let array = if let Some(array) = batch.column_by_name(column) {
        array
    } else {
        let parts = lance_core::datatypes::parse_field_path(column)?;
        let mut fields = parts.iter();
        let mut array = fields.next().and_then(|name| batch.column_by_name(name));
        for name in fields {
            array = array
                .and_then(|array| array.as_struct_opt())
                .and_then(|array| array.column_by_name(name));
        }
        array.ok_or_else(|| {
            Error::invalid_input(format!("missing column '{column}' in vector batch"))
        })?
    };
    // A projection can return a nested struct. The arrays above borrow its children.
    let vectors = array.as_fixed_size_list_opt().ok_or_else(|| {
        Error::invalid_input(format!(
            "expected fixed-size-list vectors in column '{column}'"
        ))
    })?;
    Ok(vectors.clone())
}

fn training_sample_ranges(num_rows: usize, sample_rows: usize) -> Vec<Range<u64>> {
    let sample_rows = num_rows.min(sample_rows);
    let num_chunks = sample_rows.div_ceil(TRAINING_SAMPLE_CHUNK_ROWS);
    let unsampled_rows = num_rows - sample_rows;
    (0..num_chunks)
        .map(|chunk| {
            let first_sample = chunk * TRAINING_SAMPLE_CHUNK_ROWS;
            let len = TRAINING_SAMPLE_CHUNK_ROWS.min(sample_rows - first_sample);
            let skipped = if num_chunks == 1 {
                unsampled_rows / 2
            } else {
                ((chunk as u128 * unsampled_rows as u128) / (num_chunks - 1) as u128) as usize
            };
            let start = first_sample + skipped;
            start as u64..(start + len) as u64
        })
        .collect()
}

fn allocate_sample(values: usize) -> Vec<f32> {
    const MIN_PARALLEL_CHUNK: usize = 2 * 1024 * 1024;
    let mut sample = vec![0.0; values];
    let chunk_size = MIN_PARALLEL_CHUNK.max(values.div_ceil(available_workers(8)));
    if values > chunk_size {
        // First-touch the pages on a bounded number of threads while Lance reads.
        std::thread::scope(|scope| {
            for chunk in sample.chunks_mut(chunk_size) {
                scope.spawn(move || chunk.fill(0.0));
            }
        });
    }
    sample
}

fn available_workers(max: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |parallelism| parallelism.get().min(max))
}

async fn sample_training_matrix(
    dataset: &Dataset,
    column: &str,
    dimension: usize,
    sample_rows: usize,
    filter_nan: bool,
) -> Result<Vec<f32>> {
    let num_rows = dataset.count_rows(None).await?;
    if num_rows == 0 {
        return Err(Error::invalid_input(
            "cuVS training requires at least one vector",
        ));
    }
    let sample_rows = num_rows.min(sample_rows);
    let capacity = sample_rows
        .checked_mul(dimension)
        .ok_or_else(|| Error::invalid_input("cuVS training sample size exceeds usize"))?;
    let ranges = training_sample_ranges(num_rows, sample_rows);
    let projection = Arc::new(dataset.schema().project(&[column])?);
    let mut batches = dataset.take_scan(
        Box::pin(stream::iter(ranges.into_iter().map(Ok))),
        projection,
        TRAINING_SAMPLE_READAHEAD,
    );
    let prefault = tokio::task::spawn_blocking(move || allocate_sample(capacity));
    // Start the read while the buffer is being prefaulted. Keep only the scan's
    // bounded read-ahead and copy each decoded batch directly into the sample.
    let mut batch = batches.try_next().await?;
    let mut sample = prefault
        .await
        .map_err(|error| Error::io(format!("cuVS training sample allocation failed: {error}")))?;
    let mut filled = 0;
    while let Some(current) = batch {
        let vectors = vector_column(&current, column)?;
        let vectors = if filter_nan {
            filter(&vectors, &is_finite(&vectors))?
                .as_fixed_size_list()
                .clone()
        } else {
            vectors
        };
        let values = matrix_from_vectors(&vectors)?;
        let end = filled + values.len();
        let dest = sample
            .get_mut(filled..end)
            .ok_or_else(|| Error::io("Lance returned more cuVS sample rows than requested"))?;
        dest.copy_from_slice(&values);
        filled = end;
        batch = batches.try_next().await?;
    }
    sample.truncate(filled);
    Ok(sample)
}

/// Train an IVF_PQ model with cuVS and return Arrow-native training outputs.
#[allow(clippy::too_many_arguments)]
pub async fn train_ivf_pq(
    dataset: &Dataset,
    column: &str,
    num_partitions: usize,
    metric_type: DistanceType,
    num_sub_vectors: usize,
    sample_rate: usize,
    max_iters: usize,
    num_bits: usize,
    filter_nan: bool,
) -> Result<TrainedIvfPqIndex> {
    if num_bits != 8 {
        return Err(Error::not_supported(
            "cuVS IVF_PQ currently supports only num_bits=8",
        ));
    }
    let dimension = vector_dimension(dataset, column)?;
    if num_sub_vectors == 0 || !dimension.is_multiple_of(num_sub_vectors) {
        return Err(Error::invalid_input(format!(
            "cuVS IVF_PQ requires a positive num_sub_vectors that divides vector dimension {dimension}, got {num_sub_vectors}"
        )));
    }
    for (name, value) in [
        ("num_partitions", num_partitions),
        ("sample_rate", sample_rate),
        ("max_iters", max_iters),
    ] {
        if value == 0 || u32::try_from(value).is_err() {
            return Err(Error::invalid_input(format!(
                "cuVS IVF_PQ requires a positive u32 {name}, got {value}"
            )));
        }
    }
    let sample_rows = num_partitions.saturating_mul(sample_rate).max(256 * 256);
    let mut sample =
        sample_training_matrix(dataset, column, dimension, sample_rows, filter_nan).await?;
    let rows = sample.len() / dimension;
    if rows == 0 {
        return Err(Error::invalid_input(
            "cuVS training requires at least one non-null training vector",
        ));
    }

    let device = current_device()?;
    enable_rmm_pool_from_env(device)?;
    let compute_stream = CudaStream::try_new(device)?;
    let resources = Resources::new().map_err(|error| Error::io(error.to_string()))?;
    resources
        .set_cuda_stream(compute_stream.raw())
        .map_err(|error| Error::io(error.to_string()))?;
    let index = CuvsIvfPqIndex::try_new(device)?;
    let params = create_index_params(
        metric_type,
        num_partitions,
        num_sub_vectors,
        sample_rate,
        max_iters,
        num_bits,
    )?;
    let mut tensor = HostTensorView::try_new::<f32>(&[rows, dimension], sample.as_mut_ptr().cast());
    let built = check_cuvs(
        unsafe { cuvs_sys::cuvsIvfPqBuild(resources.0, params, tensor.as_mut_ptr(), index.raw) },
        "build IVF_PQ index",
    );
    destroy_index_params(params);
    compute_stream.synchronize()?;
    built?;
    drop(sample);

    let mut centers = make_tensor_view();
    check_cuvs(
        unsafe { cuvs_sys::cuvsIvfPqIndexGetCenters(index.raw, centers.as_mut_ptr()) },
        "get IVF centroids",
    )?;
    let (values, shape) = copy_tensor_to_host_f32_2d(&resources, centers.tensor())?;
    let ivf_centroids = ivf_centroids_from_host(values, shape)?;

    let mut pq_centers = make_tensor_view();
    check_cuvs(
        unsafe { cuvs_sys::cuvsIvfPqIndexGetPqCenters(index.raw, pq_centers.as_mut_ptr()) },
        "get PQ codebook",
    )?;
    let (values, shape) = copy_tensor_to_host_f32_3d(&resources, pq_centers.tensor())?;
    let pq_codebook = pq_codebook_from_host(values, shape, num_sub_vectors, dimension, num_bits)?;

    Ok(TrainedIvfPqIndex {
        index,
        resources,
        compute_stream,
        num_partitions,
        dimension,
        num_sub_vectors,
        num_bits,
        metric_type,
        ivf_centroids,
        pq_codebook,
    })
}

struct PreparedBatch {
    vectors: FixedSizeListArray,
    row_ids: ArrayRef,
}

impl PreparedBatch {
    fn try_new(batch: RecordBatch, column: &str, filter_nan: bool) -> Result<Option<Self>> {
        let vectors = vector_column(&batch, column)?;
        let row_ids = batch
            .column_by_name(ROW_ID)
            .ok_or_else(|| Error::invalid_input(format!("transform batch is missing {ROW_ID}")))?;
        let (row_ids, vectors) = if filter_nan {
            let finite = is_finite(&vectors);
            if finite.true_count() == vectors.len() {
                (row_ids.clone(), vectors)
            } else {
                let vectors = filter(&vectors, &finite)?.as_fixed_size_list().clone();
                (filter(row_ids.as_ref(), &finite)?, vectors)
            }
        } else {
            (row_ids.clone(), vectors)
        };
        if vectors.is_empty() {
            return Ok(None);
        }
        // Prepare and convert on the worker so staging on the CUDA thread just
        // borrows the contiguous Float32 values.
        let vectors = match matrix_from_vectors(&vectors)? {
            Cow::Borrowed(_) => vectors,
            Cow::Owned(values) => FixedSizeListArray::try_new_from_values(
                Float32Array::from(values),
                vectors.value_length(),
            )?,
        };
        Ok(Some(Self { vectors, row_ids }))
    }
}

async fn prepare_batches(
    dataset: Dataset,
    column: String,
    batch_size: usize,
    dimension: usize,
    filter_nan: bool,
    sender: mpsc::Sender<PreparedBatch>,
) -> Result<()> {
    let mut fragments = dataset.fragments().iter().peekable();
    let row_bytes = dimension * size_of::<f32>();
    let workers = available_workers(4);
    // Lance may read a whole fragment eagerly. Bound the projected bytes in
    // one scan, allowing an oversized or unsized fragment to run by itself.
    while fragments.peek().is_some() {
        let mut window = Vec::new();
        let mut bytes = 0usize;
        while let Some(fragment) = fragments.peek() {
            let size = fragment
                .physical_rows
                .map_or(SCAN_WINDOW_BYTES, |rows| rows.saturating_mul(row_bytes));
            if !window.is_empty() && bytes.saturating_add(size) > SCAN_WINDOW_BYTES {
                break;
            }
            bytes = bytes.saturating_add(size);
            window.push((*fragment).clone());
            fragments.next();
        }
        let mut scanner = dataset.scan();
        scanner.with_fragments(window).project(&[&column])?;
        scanner
            .with_row_id()
            .scan_in_order(false)
            .batch_size(batch_size)
            .batch_readahead(SCAN_BATCH_READAHEAD);
        let mut prepared = scanner
            .try_into_stream()
            .await?
            .map(|batch| {
                let column = column.clone();
                async move {
                    let batch = batch?;
                    tokio::task::spawn_blocking(move || {
                        PreparedBatch::try_new(batch, &column, filter_nan)
                    })
                    .await
                    .map_err(|error| Error::io(format!("cuVS batch preparation failed: {error}")))?
                }
            })
            .buffer_unordered(workers);
        while let Some(batch) = prepared.try_next().await? {
            if let Some(batch) = batch
                && sender.send(batch).await.is_err()
            {
                return Ok(());
            }
        }
    }
    Ok(())
}

struct TransformBuffers {
    copy_stream: CudaStream,
    slots: Vec<DeviceSlot>,
}

impl Drop for TransformBuffers {
    fn drop(&mut self) {
        // RMM frees the tensors on the compute stream. Any staged copy must
        // stop using them first, including when the caller cancels the build.
        let _ = self.copy_stream.synchronize();
    }
}

struct DeviceSlot {
    input: DeviceTensor<f32>,
    labels: DeviceTensor<u32>,
    codes: DeviceTensor<u8>,
}

struct HostSlot {
    device_slot: usize,
    input_ready: CudaEvent,
    output_ready: CudaEvent,
    input: PinnedHostBuffer<f32>,
    labels: PinnedHostBuffer<u32>,
    codes: PinnedHostBuffer<u8>,
    row_ids: Option<ArrayRef>,
    output_pending: bool,
}

// SAFETY: A slot has exclusive ownership of its pinned buffers and CUDA events.
// Synchronizing an event on the drain thread waits for the device to stop using
// those buffers. The device tensors and cuVS index stay on the driver thread.
unsafe impl Send for HostSlot {}

impl HostSlot {
    fn stage(
        &mut self,
        device: &mut DeviceSlot,
        copy_stream: &CudaStream,
        batch: PreparedBatch,
    ) -> Result<()> {
        let dim = batch.vectors.value_length() as usize;
        device.input.set_shape(&[batch.vectors.len(), dim])?;
        let values = batch
            .vectors
            .values()
            .as_primitive::<Float32Type>()
            .values();
        // Arrow slices can share pages. Pinning those ranges independently can
        // leave a transfer partly registered, which CUDA rejects. Each slot
        // owns a fully pinned staging buffer through H2D completion.
        let input = self.input.prefix_mut(values.len())?;
        input.copy_from_slice(values);
        let result = device
            .input
            .copy_from_host_async(copy_stream.raw(), input)
            .and_then(|()| self.input_ready.record(copy_stream.raw()));
        if result.is_err() {
            copy_stream.synchronize()?;
        }
        result?;
        self.row_ids = Some(batch.row_ids);
        Ok(())
    }

    fn transform(&mut self, device: &mut DeviceSlot, trained: &TrainedIvfPqIndex) -> Result<()> {
        let rows = self.row_ids.as_ref().expect("input was staged").len();
        let code_width = trained.pq_code_width();
        device.labels.set_shape(&[rows])?;
        device.codes.set_shape(&[rows, code_width])?;
        let stream = trained.compute_stream.raw();
        self.input_ready.make_stream_wait(stream)?;
        let result = (|| {
            check_cuvs(
                unsafe {
                    cuvs_sys::cuvsIvfPqTransform(
                        trained.resources.0,
                        trained.index.raw,
                        device.input.as_mut_ptr(),
                        device.labels.as_mut_ptr(),
                        device.codes.as_mut_ptr(),
                    )
                },
                "encode IVF_PQ batch",
            )?;
            device
                .labels
                .copy_to_host_async(stream, self.labels.prefix_mut(rows)?)?;
            device
                .codes
                .copy_to_host_async(stream, self.codes.prefix_mut(rows * code_width)?)?;
            self.output_ready.record(stream)
        })();
        if result.is_err() {
            trained.compute_stream.synchronize()?;
        }
        result?;
        self.output_pending = true;
        Ok(())
    }

    fn drain(&mut self, code_width: usize) -> Result<RecordBatch> {
        self.output_ready.synchronize()?;
        self.output_pending = false;
        let row_ids = self.row_ids.take().expect("output was queued");
        let rows = row_ids.len();
        let labels = UInt32Array::from_iter_values(self.labels.prefix(rows)?.iter().copied());
        let codes =
            UInt8Array::from_iter_values(self.codes.prefix(rows * code_width)?.iter().copied());
        let codes = FixedSizeListArray::try_new_from_values(codes, code_width as i32)?;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(PART_ID_COLUMN, DataType::UInt32, false),
            Field::new(PQ_CODE_COLUMN, codes.data_type().clone(), true),
        ]));
        Ok(RecordBatch::try_new(
            schema,
            vec![row_ids, Arc::new(labels), Arc::new(codes)],
        )?)
    }
}

impl Drop for HostSlot {
    fn drop(&mut self) {
        if self.output_pending {
            let _ = self.output_ready.synchronize();
        } else if self.row_ids.is_some() {
            let _ = self.input_ready.synchronize();
        }
    }
}

async fn transform_batches(
    trained: &TrainedIvfPqIndex,
    batch_size: usize,
    mut prepared: mpsc::Receiver<PreparedBatch>,
    outputs: mpsc::Sender<HostSlot>,
    mut recycled: mpsc::Receiver<HostSlot>,
) -> Result<()> {
    let device = trained.compute_stream.device();
    let _device = DeviceGuard::select(device)?;
    let mut buffers = TransformBuffers {
        copy_stream: CudaStream::try_new(device)?,
        slots: Vec::new(),
    };
    let mut free = Vec::new();
    let mut staged = None;
    let code_width = trained.pq_code_width();
    let input_capacity = batch_size
        .checked_mul(trained.dimension)
        .ok_or_else(|| Error::invalid_input("cuVS input batch size exceeds usize"))?;
    let code_capacity = batch_size
        .checked_mul(code_width)
        .ok_or_else(|| Error::invalid_input("cuVS PQ batch size exceeds usize"))?;
    loop {
        let mut slot = if let Some(slot) = staged.take() {
            slot
        } else {
            let Some(batch) = prepared.recv().await else {
                break;
            };
            if buffers.slots.is_empty() {
                for device_slot in 0..TRANSFORM_SLOTS {
                    buffers.slots.push(DeviceSlot {
                        input: DeviceTensor::try_new(
                            &trained.resources,
                            device,
                            &[batch_size, trained.dimension],
                        )?,
                        labels: DeviceTensor::try_new(&trained.resources, device, &[batch_size])?,
                        codes: DeviceTensor::try_new(
                            &trained.resources,
                            device,
                            &[batch_size, code_width],
                        )?,
                    });
                    free.push(HostSlot {
                        device_slot,
                        input_ready: CudaEvent::try_new()?,
                        output_ready: CudaEvent::try_new()?,
                        input: PinnedHostBuffer::try_new(input_capacity)?,
                        labels: PinnedHostBuffer::try_new(batch_size)?,
                        codes: PinnedHostBuffer::try_new(code_capacity)?,
                        row_ids: None,
                        output_pending: false,
                    });
                }
                // The copy stream can use the input tensors once RMM's
                // allocations on the compute stream have completed.
                trained.compute_stream.synchronize()?;
            }
            let mut slot = match free.pop() {
                Some(slot) => slot,
                None => match recycled.recv().await {
                    Some(slot) => slot,
                    None => return Ok(()),
                },
            };
            slot.stage(
                &mut buffers.slots[slot.device_slot],
                &buffers.copy_stream,
                batch,
            )?;
            slot
        };
        // cuVS blocks until the transform finishes. Stage the next prepared
        // batch on the copy stream before starting this transform.
        if let Some(mut next) = free.pop().or_else(|| recycled.try_recv().ok()) {
            if let Ok(batch) = prepared.try_recv() {
                next.stage(
                    &mut buffers.slots[next.device_slot],
                    &buffers.copy_stream,
                    batch,
                )?;
                staged = Some(next);
            } else {
                free.push(next);
            }
        }
        slot.transform(&mut buffers.slots[slot.device_slot], trained)?;
        if outputs.send(slot).await.is_err() {
            break;
        }
    }
    Ok(())
}

async fn append_batches(
    mut artifact: PartitionArtifactBuilder,
    code_width: usize,
    mut outputs: mpsc::Receiver<HostSlot>,
    recycled: mpsc::Sender<HostSlot>,
) -> Result<PartitionArtifactBuilder> {
    while let Some(mut slot) = outputs.recv().await {
        let (slot, batch) = tokio::task::spawn_blocking(move || {
            let batch = slot.drain(code_width)?;
            Ok::<_, Error>((slot, batch))
        })
        .await
        .map_err(|error| Error::io(format!("cuVS batch drain failed: {error}")))??;
        let _ = recycled.send(slot).await;
        artifact.append_batch(&batch).await?;
    }
    Ok(artifact)
}

/// Build a partition-local IVF_PQ artifact from a trained model.
///
/// Pass the artifact URI and model arrays to Lance to finalize the index.
///
/// `bucket_buffer_rows` sets the rows staged per bucket before the artifact
/// writer flushes; `None` keeps the writer's default.
#[allow(clippy::too_many_arguments)]
pub async fn assign_ivf_pq_to_artifact(
    dataset: &Dataset,
    column: &str,
    trained: &TrainedIvfPqIndex,
    artifact_uri: &str,
    batch_size: usize,
    filter_nan: bool,
    storage_options: Option<&HashMap<String, String>>,
    bucket_buffer_rows: Option<NonZeroUsize>,
) -> Result<Vec<String>> {
    if batch_size == 0 {
        return Err(Error::invalid_input(
            "cuVS batch_size must be greater than zero",
        ));
    }
    let dimension = vector_dimension(dataset, column)?;
    if dimension != trained.dimension {
        return Err(Error::invalid_input(format!(
            "cuVS model dimension {} does not match column dimension {dimension}",
            trained.dimension
        )));
    }
    let code_width = trained.pq_code_width();
    let mut artifact = PartitionArtifactBuilder::try_new(
        artifact_uri,
        trained.num_partitions,
        code_width,
        storage_options,
    )
    .await?;
    if let Some(rows) = bucket_buffer_rows {
        artifact = artifact.with_bucket_buffer_rows(rows)?;
    }
    let (prepared_tx, prepared_rx) = mpsc::channel(available_workers(4));
    let (output_tx, output_rx) = mpsc::channel(TRANSFORM_SLOTS);
    let (recycle_tx, recycle_rx) = mpsc::channel(TRANSFORM_SLOTS);
    let prepare = AbortOnDropHandle::new(tokio::spawn(prepare_batches(
        dataset.clone(),
        column.to_owned(),
        batch_size,
        dimension,
        filter_nan,
        prepared_tx,
    )));
    let append = AbortOnDropHandle::new(tokio::spawn(append_batches(
        artifact, code_width, output_rx, recycle_tx,
    )));
    let (_, _, mut artifact) = futures::try_join!(
        async {
            prepare
                .await
                .map_err(|error| Error::io(format!("cuVS prepare task failed: {error}")))?
        },
        transform_batches(trained, batch_size, prepared_rx, output_tx, recycle_rx),
        async {
            append
                .await
                .map_err(|error| Error::io(format!("cuVS append task failed: {error}")))?
        },
    )?;
    // Only publish the manifest after every stage has completed successfully.
    // Lance receives the model separately as Arrow arrays.
    artifact.finish("", None).await
}

/// Execute training and artifact generation as one backend build request.
pub async fn build_vector_index(
    dataset: &Dataset,
    params: VectorIndexBuildParams,
) -> Result<VectorIndexBuildOutput> {
    CuvsVectorBuildBackend.build(dataset, params).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_sample_covers_disjoint_ranges_with_a_partial_last_chunk() {
        let num_rows = 20_000;
        let sample_rows = 17_000;
        let ranges = training_sample_ranges(num_rows, sample_rows);
        assert_eq!(ranges.first().unwrap().start, 0);
        assert_eq!(ranges.last().unwrap().end, num_rows as u64);
        assert_eq!(
            ranges.iter().map(|r| r.end - r.start).sum::<u64>(),
            sample_rows as u64
        );
        assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start));
    }
}
