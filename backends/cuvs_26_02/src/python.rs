// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! PyO3 bindings for the public Python package surface.

use crate::backend::{TrainedIvfPqIndex, assign_ivf_pq_to_artifact, train_ivf_pq};
use arrow_array::Array;
use arrow_pyarrow::ToPyArrow;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::{DEFAULT_INDEX_CACHE_SIZE, DEFAULT_METADATA_CACHE_SIZE};
use lance::io::ObjectStoreRegistry;
use lance::session::Session;
use lance_io::object_store::providers::local::FileStoreProvider;
use lance_linalg::distance::DistanceType;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use send_wrapper::SendWrapper;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::runtime::Runtime;

#[pyclass(
    name = "IvfPqTrainingOutput",
    module = "lance_cuvs_backend_cu12._native",
    unsendable
)]
/// Python wrapper around a trained cuVS IVF_PQ model.
struct PyTrainedIvfPqIndex {
    inner: TrainedIvfPqIndex,
}

#[pymethods]
impl PyTrainedIvfPqIndex {
    #[getter]
    /// Number of trained IVF partitions.
    fn num_partitions(&self) -> usize {
        self.inner.num_partitions()
    }

    #[getter]
    /// Number of PQ subvectors.
    fn num_sub_vectors(&self) -> usize {
        self.inner.num_sub_vectors
    }

    #[getter]
    /// Number of bits per PQ code.
    fn num_bits(&self) -> usize {
        self.inner.num_bits()
    }

    #[getter]
    /// Distance metric used during training.
    fn metric_type(&self) -> &'static str {
        match self.inner.metric_type() {
            DistanceType::L2 => "L2",
            DistanceType::Cosine => "Cosine",
            DistanceType::Dot => "Dot",
            _ => "Unknown",
        }
    }

    /// Return IVF centroids as a `pyarrow.FixedSizeListArray`.
    fn ivf_centroids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.ivf_centroids().to_data().to_pyarrow(py)
    }

    /// Return the PQ codebook as a `pyarrow.FixedSizeListArray`.
    fn pq_codebook<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.pq_codebook().to_data().to_pyarrow(py)
    }
}

#[pyclass(
    name = "IvfPqArtifactOutput",
    module = "lance_cuvs_backend_cu12._native",
    unsendable
)]
/// Python wrapper around a partition-local artifact build result.
struct PyPartitionArtifactBuildOutput {
    artifact_uri: String,
    files: Vec<String>,
}

#[pymethods]
impl PyPartitionArtifactBuildOutput {
    #[getter]
    /// Root URI of the generated artifact.
    fn artifact_uri(&self) -> &str {
        &self.artifact_uri
    }

    #[getter]
    /// Relative file names produced under the artifact root.
    fn files(&self) -> Vec<String> {
        self.files.clone()
    }
}

fn parse_distance_type(metric: &str) -> PyResult<DistanceType> {
    match metric.to_ascii_lowercase().as_str() {
        "l2" | "euclidean" => Ok(DistanceType::L2),
        "cosine" => Ok(DistanceType::Cosine),
        "dot" => Ok(DistanceType::Dot),
        other => Err(PyValueError::new_err(format!(
            "unsupported metric_type for cuVS IVF_PQ: {other}"
        ))),
    }
}

/// Rewrite a local dataset URI to Lance's `file+direct://` scheme, so this
/// backend's dataset reads (the training sample and the artifact scan) use
/// O_DIRECT and bypass the page cache. Other URIs are returned unchanged. Only
/// the backend's own dataset handle changes: the artifact it writes, and
/// Lance's merge that reads it, keep their buffered stores.
fn direct_io_uri(dataset_uri: &str) -> String {
    let local_path = if let Some(path) = dataset_uri.strip_prefix("file://") {
        path.to_string()
    } else if dataset_uri.starts_with("file+direct://") {
        return dataset_uri.to_string();
    } else if dataset_uri.contains("://") {
        log::warn!("direct_io ignored for non-local dataset {dataset_uri}");
        return dataset_uri.to_string();
    } else {
        match std::fs::canonicalize(dataset_uri) {
            Ok(path) => path.to_string_lossy().into_owned(),
            // Let the dataset load report the problem.
            Err(_) => return dataset_uri.to_string(),
        }
    };
    format!("file+direct://{local_path}")
}

/// Lance does not register `file+direct` by default, because it bypasses the
/// page cache, so a dataset opened through that scheme needs a session whose
/// registry opts in.
fn direct_io_registry() -> ObjectStoreRegistry {
    let registry = ObjectStoreRegistry::default();
    registry.insert("file+direct", Arc::new(FileStoreProvider));
    registry
}

async fn load_dataset(
    uri: &str,
    version: Option<u64>,
    storage_options: Option<HashMap<String, String>>,
    direct_io: bool,
) -> lance::Result<lance::Dataset> {
    let mut builder = if direct_io {
        let direct = direct_io_uri(uri);
        if direct != uri {
            log::info!("dataset reads use O_DIRECT via {direct}");
        }
        let session = Session::new(
            DEFAULT_INDEX_CACHE_SIZE,
            DEFAULT_METADATA_CACHE_SIZE,
            Arc::new(direct_io_registry()),
        );
        DatasetBuilder::from_uri(direct).with_session(Arc::new(session))
    } else {
        DatasetBuilder::from_uri(uri)
    };
    if let Some(version) = version {
        builder = builder.with_version(version);
    }
    if let Some(storage_options) = storage_options {
        builder = builder.with_storage_options(storage_options);
    }
    builder.load().await
}

fn runtime() -> lance::Result<Runtime> {
    Runtime::new().map_err(|error| lance::Error::io(error.to_string()))
}

#[pyfunction]
#[pyo3(
    signature = (
        dataset_uri,
        column,
        *,
        dataset_version = None,
        metric_type = "L2",
        num_partitions,
        num_sub_vectors,
        sample_rate = 256,
        max_iters = 50,
        num_bits = 8,
        filter_nan = true,
        storage_options = None,
        direct_io = false,
    )
)]
#[pyo3(name = "train_ivf_pq")]
/// Train an IVF_PQ model and return Arrow-native training outputs.
#[allow(clippy::too_many_arguments)]
fn train_ivf_pq_py(
    py: Python<'_>,
    dataset_uri: String,
    column: String,
    dataset_version: Option<u64>,
    metric_type: &str,
    num_partitions: usize,
    num_sub_vectors: usize,
    sample_rate: usize,
    max_iters: usize,
    num_bits: usize,
    filter_nan: bool,
    storage_options: Option<HashMap<String, String>>,
    direct_io: bool,
) -> PyResult<Py<PyTrainedIvfPqIndex>> {
    let metric_type = parse_distance_type(metric_type)?;
    // PyO3 uses Send to approximate Ungil on stable Rust. The wrapper only
    // contains a native model and permits access or destruction on this thread.
    let trained = py
        .detach(move || {
            runtime()?.block_on(async {
                let dataset =
                    load_dataset(&dataset_uri, dataset_version, storage_options, direct_io).await?;
                train_ivf_pq(
                    &dataset,
                    &column,
                    num_partitions,
                    metric_type,
                    num_sub_vectors,
                    sample_rate,
                    max_iters,
                    num_bits,
                    filter_nan,
                )
                .await
                .map(SendWrapper::new)
            })
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

    Py::new(
        py,
        PyTrainedIvfPqIndex {
            inner: trained.take(),
        },
    )
}

#[pyfunction]
#[pyo3(
    signature = (
        dataset_uri,
        column,
        *,
        artifact_uri,
        training,
        dataset_version = None,
        batch_size = 1024 * 128,
        filter_nan = true,
        storage_options = None,
        direct_io = false,
    )
)]
/// Encode a dataset into a partition-local IVF_PQ artifact.
#[allow(clippy::too_many_arguments)]
fn build_ivf_pq_artifact<'py>(
    py: Python<'py>,
    dataset_uri: String,
    column: String,
    artifact_uri: String,
    training: PyRef<'py, PyTrainedIvfPqIndex>,
    dataset_version: Option<u64>,
    batch_size: usize,
    filter_nan: bool,
    storage_options: Option<HashMap<String, String>>,
    direct_io: bool,
) -> PyResult<Py<PyPartitionArtifactBuildOutput>> {
    // Keep the PyRef attached here. Only lend the native model to the
    // detached closure, which runs synchronously on the calling thread.
    let trained = SendWrapper::new(&training.inner);
    let artifact_path = &artifact_uri;
    let files = py
        .detach(move || {
            runtime()?.block_on(async {
                let dataset = load_dataset(
                    &dataset_uri,
                    dataset_version,
                    storage_options.clone(),
                    direct_io,
                )
                .await?;
                assign_ivf_pq_to_artifact(
                    &dataset,
                    &column,
                    *trained,
                    artifact_path,
                    batch_size,
                    filter_nan,
                    storage_options.as_ref(),
                )
                .await
            })
        })
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;

    Py::new(
        py,
        PyPartitionArtifactBuildOutput {
            artifact_uri,
            files,
        },
    )
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = env_logger::Builder::from_env(env_logger::Env::new().filter_or("LANCE_LOG", "warn"))
        .try_init();
    m.add_class::<PyTrainedIvfPqIndex>()?;
    m.add_class::<PyPartitionArtifactBuildOutput>()?;
    m.add_function(wrap_pyfunction!(train_ivf_pq_py, m)?)?;
    m.add_function(wrap_pyfunction!(build_ivf_pq_artifact, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_io_registry_provides_file_direct() {
        assert!(
            ObjectStoreRegistry::default()
                .get_provider("file+direct")
                .is_none()
        );
        assert!(direct_io_registry().get_provider("file+direct").is_some());
    }

    #[test]
    fn direct_io_uri_rewrites_local_paths() {
        assert_eq!(direct_io_uri("file:///data/ds"), "file+direct:///data/ds");
        let dir = std::env::temp_dir();
        let rewritten = direct_io_uri(dir.to_str().unwrap());
        assert!(rewritten.starts_with("file+direct:///"));
    }

    #[test]
    fn direct_io_uri_leaves_other_uris_alone() {
        assert_eq!(direct_io_uri("s3://bucket/ds"), "s3://bucket/ds");
        assert_eq!(
            direct_io_uri("file+direct:///data/ds"),
            "file+direct:///data/ds"
        );
        assert_eq!(direct_io_uri("/no/such/path"), "/no/such/path");
    }
}
