"""Python bindings for the experimental `pylance-cuvs` backend package."""

from __future__ import annotations

import os
import tempfile

from ._native import (
    IvfPqArtifactOutput,
    IvfPqTrainingOutput,
)
from ._native import (
    build_ivf_pq_artifact as _build_ivf_pq_artifact,
)
from ._native import (
    train_ivf_pq as _train_ivf_pq,
)


def _dataset_uri(dataset_uri: str | os.PathLike[str]) -> str:
    if isinstance(dataset_uri, (str, os.PathLike)):
        return os.fspath(dataset_uri)

    raise TypeError("dataset_uri must be a dataset URI/path")


def train_ivf_pq(
    dataset_uri: str | os.PathLike[str],
    column: str,
    *,
    dataset_version: int | None = None,
    metric_type: str = "L2",
    num_partitions: int,
    num_sub_vectors: int,
    sample_rate: int = 256,
    max_iters: int = 50,
    num_bits: int = 8,
    filter_nan: bool = True,
    storage_options: dict[str, str] | None = None,
) -> IvfPqTrainingOutput:
    """Train an IVF_PQ model with cuVS.

    Parameters
    ----------
    dataset_uri:
        URI or local path of the Lance dataset to read. The URI may select a branch.
        Use a ``file+direct://`` URI to read a local dataset with O_DIRECT,
        bypassing the page cache.
    dataset_version:
        Numeric snapshot on the selected branch. Defaults to the branch tip.
    column:
        Name of the vector column.
    metric_type:
        Distance metric understood by cuVS. Supported values are ``"L2"``,
        ``"Cosine"``, and ``"Dot"``.
    num_partitions:
        Number of IVF partitions to train.
    num_sub_vectors:
        Number of PQ subvectors.
    sample_rate:
        Training sample rate used to size the sampled training set.
    max_iters:
        Maximum number of cuVS k-means iterations.
    num_bits:
        Number of bits per PQ code. cuVS currently supports only ``8`` here.
    filter_nan:
        Whether to drop null or non-finite vectors before training.
    storage_options:
        Options for opening the dataset storage.

    Returns
    -------
    IvfPqTrainingOutput
        A reusable training object whose centroids and PQ codebook are exposed
        as Arrow arrays.
    """
    return _train_ivf_pq(
        dataset_uri=_dataset_uri(dataset_uri),
        column=column,
        dataset_version=dataset_version,
        metric_type=metric_type,
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        sample_rate=sample_rate,
        max_iters=max_iters,
        num_bits=num_bits,
        filter_nan=filter_nan,
        storage_options=storage_options,
    )


def build_ivf_pq_artifact(
    dataset_uri: str | os.PathLike[str],
    column: str,
    *,
    training: IvfPqTrainingOutput,
    artifact_uri: str | os.PathLike[str] | None = None,
    dataset_version: int | None = None,
    batch_size: int = 1024 * 128,
    filter_nan: bool = True,
    storage_options: dict[str, str] | None = None,
    bucket_buffer_rows: int | None = None,
) -> IvfPqArtifactOutput:
    """Encode a dataset into a partition-local IVF_PQ artifact.

    Parameters
    ----------
    dataset_uri:
        URI or local path of the Lance dataset to encode. The URI may select a branch.
        Use a ``file+direct://`` URI to read a local dataset with O_DIRECT,
        bypassing the page cache.
    dataset_version:
        Numeric snapshot on the selected branch. Defaults to the branch tip.
    column:
        Name of the vector column.
    training:
        A training result previously returned by :func:`train_ivf_pq`.
    artifact_uri:
        Destination directory for the partition-local artifact. This must
        resolve to the local filesystem. A temporary directory is created when
        omitted.
    batch_size:
        Number of rows per transform batch.
    filter_nan:
        Whether to drop null or non-finite vectors during artifact build.
    storage_options:
        Options for the dataset and artifact storage.
    bucket_buffer_rows:
        Rows staged per bucket before the artifact writer flushes. ``None``
        keeps the writer's default. A larger value writes larger contiguous
        ranges per partition, so the merge reads fewer, larger ranges, at the
        cost of staging memory (about ``bucket_buffer_rows * min(num_partitions,
        256) * (12 + pq_code_width)`` bytes, plus a few GiB of overhead) and a
        longer final flush. It must be positive.

    Returns
    -------
    IvfPqArtifactOutput
        The partition-local artifact metadata. Callers can feed its
        ``artifact_uri`` back into Lance finalization.
    """
    if artifact_uri is None:
        artifact_uri = tempfile.mkdtemp(prefix="lance-cuvs-artifact-")

    return _build_ivf_pq_artifact(
        dataset_uri=_dataset_uri(dataset_uri),
        column=column,
        artifact_uri=os.fspath(artifact_uri),
        training=training,
        dataset_version=dataset_version,
        batch_size=batch_size,
        filter_nan=filter_nan,
        storage_options=storage_options,
        bucket_buffer_rows=bucket_buffer_rows,
    )


__all__ = [
    "IvfPqArtifactOutput",
    "IvfPqTrainingOutput",
    "build_ivf_pq_artifact",
    "train_ivf_pq",
]
