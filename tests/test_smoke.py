# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import lance
import lance_cuvs
import numpy as np
import pyarrow as pa
import pytest
from lance.file import LanceFileReader

DIM = 16
ROWS = 4096
NUM_PARTITIONS = 8
NUM_SUB_VECTORS = 4
NUM_BITS = 8


def _has_visible_gpu() -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False

    result = subprocess.run(
        [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def _require_gpu() -> None:
    if _has_visible_gpu():
        return

    message = "pylance-cuvs smoke test requires a CUDA-capable GPU"
    if os.environ.get("LANCE_CUVS_REQUIRE_GPU") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _vector_array(rows: int, dim: int) -> pa.FixedSizeListArray:
    values = pa.array(
        [row + axis / 100.0 for row in range(rows) for axis in range(dim)],
        type=pa.float32(),
    )
    return pa.FixedSizeListArray.from_arrays(values, dim)


@pytest.mark.gpu
def test_train_and_build_ivf_pq_artifact(tmp_path: Path) -> None:
    _require_gpu()

    dataset_uri = tmp_path / "dataset.lance"
    artifact_uri = tmp_path / "artifact"

    table = pa.table({"vector": _vector_array(ROWS, DIM)})
    lance.write_dataset(table, dataset_uri)

    training = lance_cuvs.train_ivf_pq(
        dataset_uri,
        "vector",
        metric_type="L2",
        num_partitions=NUM_PARTITIONS,
        num_sub_vectors=NUM_SUB_VECTORS,
        sample_rate=4,
        max_iters=20,
        num_bits=NUM_BITS,
        filter_nan=False,
    )

    assert training.num_partitions == NUM_PARTITIONS
    assert training.num_sub_vectors == NUM_SUB_VECTORS
    assert training.num_bits == NUM_BITS
    assert training.metric_type == "L2"

    ivf_centroids = training.ivf_centroids()
    pq_codebook = training.pq_codebook()

    assert isinstance(ivf_centroids, pa.FixedSizeListArray)
    assert len(ivf_centroids) == NUM_PARTITIONS
    assert ivf_centroids.type.list_size == DIM

    assert isinstance(pq_codebook, pa.FixedSizeListArray)
    assert len(pq_codebook) == NUM_SUB_VECTORS * (1 << NUM_BITS)
    assert pq_codebook.type.list_size == DIM // NUM_SUB_VECTORS

    artifact = lance_cuvs.build_ivf_pq_artifact(
        dataset_uri,
        "vector",
        training=training,
        artifact_uri=artifact_uri,
        batch_size=1024,
        filter_nan=False,
    )

    assert artifact.artifact_uri == str(artifact_uri)
    assert artifact.files
    assert artifact_uri.is_dir()

    for relative_path in artifact.files:
        assert (artifact_uri / relative_path).is_file(), relative_path


def _vector_table(vectors: np.ndarray, mask: pa.BooleanArray | None = None) -> pa.Table:
    return pa.table(
        {
            "id": pa.array(np.arange(len(vectors))),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vectors.ravel()), vectors.shape[1], mask=mask
            ),
        }
    )


@pytest.mark.gpu
def test_backend_reads_a_pinned_branch_version(tmp_path: Path) -> None:
    _require_gpu()

    null_id, nan_id, infinite_id = 17, 333, 2037
    vectors = np.random.default_rng(23).standard_normal((ROWS, DIM), dtype=np.float32)
    vectors[nan_id, 0] = np.nan
    vectors[infinite_id, 0] = np.inf
    table = _vector_table(vectors, mask=pa.array(np.arange(ROWS) == null_id))
    branch = lance.write_dataset(table, tmp_path / "dataset").create_branch("snapshot")
    version = branch.version
    branch.delete("id >= 0")
    assert lance.dataset(branch.uri).count_rows() == 0

    training = lance_cuvs.train_ivf_pq(
        branch.uri,
        "vector",
        dataset_version=version,
        storage_options={},
        num_partitions=NUM_PARTITIONS,
        num_sub_vectors=NUM_SUB_VECTORS,
        sample_rate=16,
        max_iters=10,
    )
    artifact_path = tmp_path / "artifact"
    artifact = lance_cuvs.build_ivf_pq_artifact(
        branch.uri,
        "vector",
        dataset_version=version,
        storage_options={},
        training=training,
        artifact_uri=artifact_path,
        batch_size=333,
    )
    expected_ids = set(range(ROWS)) - {null_id, nan_id, infinite_id}
    manifest = json.loads((artifact_path / "manifest.json").read_text())
    assert sum(partition["num_rows"] for partition in manifest["partitions"]) == len(
        expected_ids
    )
    row_ids = []
    for filename in artifact.files:
        if filename.endswith(".lance"):
            reader = LanceFileReader(str(artifact_path / filename), columns=["_rowid"])
            row_ids.extend(reader.read_all().to_table()["_rowid"].to_pylist())
    assert sorted(row_ids) == sorted(expected_ids)


def _require_direct_io(path: Path) -> None:
    """Skip when the filesystem under ``path`` rejects O_DIRECT (e.g. tmpfs)."""
    probe = path / "direct_io_probe"
    try:
        os.close(os.open(probe, os.O_CREAT | os.O_WRONLY | os.O_DIRECT))
    except OSError as error:
        pytest.skip(f"filesystem does not support O_DIRECT: {error}")
    finally:
        probe.unlink(missing_ok=True)


def _artifact_row_ids(artifact_path: Path, files: list[str]) -> list[int]:
    row_ids = []
    for filename in files:
        if filename.endswith(".lance"):
            reader = LanceFileReader(str(artifact_path / filename), columns=["_rowid"])
            row_ids.extend(reader.read_all().to_table()["_rowid"].to_pylist())
    return sorted(row_ids)


@pytest.mark.gpu
def test_direct_io_reads_match_buffered_reads(tmp_path: Path) -> None:
    _require_gpu()
    _require_direct_io(tmp_path)

    vectors = np.random.default_rng(91).standard_normal((ROWS, DIM), dtype=np.float32)
    uri = tmp_path / "dataset"
    lance.write_dataset(_vector_table(vectors), uri, max_rows_per_file=ROWS // 4)

    training_args = {
        "num_partitions": NUM_PARTITIONS,
        "num_sub_vectors": NUM_SUB_VECTORS,
        "sample_rate": 16,
        "max_iters": 10,
    }
    # Training with direct I/O exercises the sample read path.
    direct_uri = f"file+direct://{uri}"
    lance_cuvs.train_ivf_pq(direct_uri, "vector", **training_args)
    training = lance_cuvs.train_ivf_pq(uri, "vector", **training_args)

    results = {}
    for direct_io in (False, True):
        artifact_path = tmp_path / f"artifact_{direct_io}"
        artifact = lance_cuvs.build_ivf_pq_artifact(
            direct_uri if direct_io else uri,
            "vector",
            training=training,
            artifact_uri=artifact_path,
            batch_size=333,
        )
        manifest = json.loads((artifact_path / "manifest.json").read_text())
        results[direct_io] = (
            _artifact_row_ids(artifact_path, artifact.files),
            [partition["num_rows"] for partition in manifest["partitions"]],
        )

    # Row ids are addresses: fragment id in the high 32 bits, row offset below.
    rows_per_file = ROWS // 4
    expected = [
        (row // rows_per_file) << 32 | row % rows_per_file for row in range(ROWS)
    ]
    assert results[True][0] == expected
    assert results[True] == results[False]


@pytest.mark.gpu
def test_bucket_buffer_rows_changes_layout_not_contents(tmp_path: Path) -> None:
    _require_gpu()

    vectors = np.random.default_rng(93).standard_normal((ROWS, DIM), dtype=np.float32)
    uri = tmp_path / "dataset"
    lance.write_dataset(_vector_table(vectors), uri)
    training = lance_cuvs.train_ivf_pq(
        uri,
        "vector",
        num_partitions=NUM_PARTITIONS,
        num_sub_vectors=NUM_SUB_VECTORS,
        sample_rate=16,
        max_iters=10,
    )

    results = {}
    for rows in (None, 64, 1 << 20):
        artifact_path = tmp_path / f"artifact_{rows}"
        artifact = lance_cuvs.build_ivf_pq_artifact(
            uri,
            "vector",
            training=training,
            artifact_uri=artifact_path,
            batch_size=333,
            bucket_buffer_rows=rows,
        )
        manifest = json.loads((artifact_path / "manifest.json").read_text())
        results[rows] = (
            _artifact_row_ids(artifact_path, artifact.files),
            [partition["num_rows"] for partition in manifest["partitions"]],
        )

    # A smaller or larger staging buffer changes how rows are laid out in the
    # bucket files, not which rows land in which partition.
    assert results[64] == results[None]
    assert results[1 << 20] == results[None]

    with pytest.raises(ValueError, match="bucket_buffer_rows must be positive"):
        lance_cuvs.build_ivf_pq_artifact(
            uri,
            "vector",
            training=training,
            artifact_uri=tmp_path / "artifact_zero",
            bucket_buffer_rows=0,
        )


@pytest.mark.gpu
def test_direct_io_is_only_used_for_file_direct_uris(tmp_path: Path) -> None:
    _require_gpu()
    _require_direct_io(tmp_path)

    vectors = np.random.default_rng(92).standard_normal((ROWS, DIM), dtype=np.float32)
    uri = tmp_path / "dataset"
    lance.write_dataset(_vector_table(vectors), uri)
    script = (
        "import sys, lance_cuvs;"
        "lance_cuvs.train_ivf_pq(sys.argv[1], 'vector', num_partitions=8,"
        " num_sub_vectors=4, sample_rate=16, max_iters=5)"
    )

    def run(dataset_uri: str) -> str:
        result = subprocess.run(
            [sys.executable, "-c", script, dataset_uri],
            capture_output=True,
            check=True,
            env={**os.environ, "LANCE_LOG": "info"},
            text=True,
        )
        return result.stderr

    marker = "O_DIRECT via file+direct://"
    assert marker not in run(str(uri))
    assert marker not in run(f"file://{uri}")
    assert marker in run(f"file+direct://{uri}")


def _call_while_checking_python_progress(native_function, **kwargs):
    ready, entered, progressed = Event(), Event(), Event()

    def run_python():
        ready.set()
        entered.wait()
        progressed.set()

    def on_native_call(_frame, event, function):
        if event == "c_call" and function is native_function:
            entered.set()

    worker = Thread(target=run_python, daemon=True)
    worker.start()
    ready.wait()
    profile = sys.getprofile()
    interval = sys.getswitchinterval()
    try:
        # Wake the waiter at native entry and prevent ordinary bytecode
        # scheduling from satisfying this check before or after the call.
        sys.setswitchinterval(30)
        sys.setprofile(on_native_call)
        output = native_function(**kwargs)
        assert progressed.is_set(), f"{native_function.__name__} held the GIL"
        return output
    finally:
        sys.setprofile(profile)
        sys.setswitchinterval(interval)
        entered.set()
        worker.join()


@pytest.mark.gpu
def test_cuvs_native_calls_release_the_gil(tmp_path: Path) -> None:
    _require_gpu()
    from lance_cuvs._loader import load_backend

    backend = load_backend()
    vectors = np.random.default_rng(57).standard_normal((ROWS, DIM), dtype=np.float32)
    uri = str(tmp_path / "dataset")
    lance.write_dataset(_vector_table(vectors), uri)
    training = _call_while_checking_python_progress(
        backend._train_ivf_pq,
        dataset_uri=uri,
        column="vector",
        num_partitions=NUM_PARTITIONS,
        num_sub_vectors=NUM_SUB_VECTORS,
    )
    _call_while_checking_python_progress(
        backend._build_ivf_pq_artifact,
        dataset_uri=uri,
        column="vector",
        training=training,
        artifact_uri=str(tmp_path / "artifact"),
        batch_size=333,
    )


def _indexed_recall(
    dataset: lance.LanceDataset, queries: np.ndarray, exact_ids: np.ndarray
) -> float:
    hits = 0
    for query, expected in zip(queries, exact_ids, strict=True):
        scanner = dataset.scanner(
            columns=["id", "_distance"],
            nearest={
                "column": "vector",
                "q": query,
                "k": len(expected),
                "minimum_nprobes": 6,
                "maximum_nprobes": 6,
                "use_index": True,
            },
        )
        actual = set(scanner.to_table()["id"].to_pylist())
        assert len(actual) == len(expected)
        hits += len(actual.intersection(expected))
    plan = scanner.explain_plan()
    assert "ANNSubIndex" in plan, plan
    assert "KNNVectorDistance" not in plan, plan
    return hits / exact_ids.size


@pytest.mark.gpu
def test_lance_create_index_cuvs_branch_recall(tmp_path: Path) -> None:
    _require_gpu()

    rng = np.random.default_rng(7409)
    vectors = rng.standard_normal((8192, DIM), dtype=np.float32)
    queries = rng.standard_normal((64, DIM), dtype=np.float32)
    table = _vector_table(vectors)
    rows_per_file = len(vectors) // 4
    main = lance.write_dataset(table.slice(0, rows_per_file), tmp_path / "gpu")
    branch = main.create_branch("cuvs-ann")
    branch.insert(table.slice(rows_per_file), max_rows_per_file=rows_per_file)
    snapshot = lance.dataset(branch.uri, version=branch.version)
    fragment_ids = {fragment.fragment_id for fragment in snapshot.get_fragments()}
    assert len(fragment_ids) == 4
    cpu = lance.write_dataset(table, tmp_path / "cpu", max_rows_per_file=rows_per_file)

    index_params = {
        "index_type": "IVF_PQ",
        "metric": "L2",
        "name": "vector_idx",
        "num_partitions": NUM_PARTITIONS,
        "num_sub_vectors": NUM_SUB_VECTORS,
        "num_bits": NUM_BITS,
        "sample_rate": 256,
        "max_iters": 20,
    }
    index_uuid = str(uuid4())
    snapshot.create_index(
        "vector",
        accelerator="cuvs",
        cuvs_batch_size=777,
        index_uuid=index_uuid,
        **index_params,
    )
    cpu.create_index("vector", **index_params)
    gpu_indexed = lance.dataset(branch.uri)
    cpu_indexed = lance.dataset(cpu.uri)
    assert gpu_indexed.version > branch.version
    assert not lance.dataset(main.uri).describe_indices()
    [index] = gpu_indexed.describe_indices()
    [segment] = index.segments
    assert segment.uuid == index_uuid
    assert set(segment.fragment_ids) == fragment_ids
    assert index.num_rows_indexed == len(vectors)

    # Ground truth comes from held-out queries and a full-precision scan of
    # the source vectors, independently of both Lance indexes.
    exact_ids = np.stack(
        [np.argsort(np.sum((vectors - query) ** 2, axis=1))[:10] for query in queries]
    )
    gpu_recall = _indexed_recall(gpu_indexed, queries, exact_ids)
    cpu_recall = _indexed_recall(cpu_indexed, queries, exact_ids)
    print(
        f"recall@10 (64 held-out queries): cuVS={gpu_recall:.6f}, CPU={cpu_recall:.6f}"
    )
    assert gpu_recall >= 0.5
    assert cpu_recall >= 0.5
