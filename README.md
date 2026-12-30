# pylance-cuvs

`pylance-cuvs` provides cuVS-backed IVF_PQ training and artifact building for
Lance datasets.

It covers one narrow part of the indexing pipeline:

1. Train an IVF_PQ model with cuVS.
2. Build a partition-local artifact from a Lance dataset.
3. Pass the training output and artifact back to Lance for finalization.

It does **not** create or register a Lance index on your behalf.

## Requirements

- Linux
- Python 3.12+
- CUDA 12 runtime available on the machine
- cuVS runtime `libcuvs-cu12==26.2.0`
- A matching backend package: `pylance-cuvs-cu12`
- A Lance build at commit `8000a489ec9faff1ceeaf22fdce94b2bb37d2551`
  or a descendant that preserves the same vector-build APIs

## Installation

Install the loader, the matching backend package, and the cuVS runtime into the
same Python environment:

- `pylance-cuvs`
- `pylance-cuvs-cu12`
- `libcuvs-cu12==26.2.0`

Published beta releases are wheel-only. Source distributions are not supported.

Release versions are injected from the git tag during the publish workflow.

If you are working from this repository, the shortest local setup is:

```bash
just sync-dev
just backend-develop
```

For a Float32 vector column, Lance can call this backend during index creation
with `LanceDataset.create_index(..., index_type="IVF_PQ", accelerator="cuvs")`.
Lance pins training and encoding to the dataset snapshot being indexed.

The loader chooses the backend from the installed cuVS runtime package. You can
override detection when needed:

```bash
export LANCE_CUVS_BACKEND=cu12
```

Legacy overrides such as `cuvs-26-02` are still accepted for compatibility.

`LANCE_CUVS_BACKEND=experimental` selects a separate backend that is never
chosen automatically. It is compiled against a cuVS checkout rather than the
released `26.2.0` crates, so a pull request, nightly, or local cuVS commit can
be tried without waiting for a release. The checkout's git revision is logged
at startup (`LANCE_LOG=info`) because `cuvsVersionGet` only reports `x.y.z`.
A major.minor mismatch with that checkout is a warning.

## Quick Start

```python
from pathlib import Path

import lance
import lance_cuvs
import pyarrow as pa


def vector_array(rows: int, dim: int) -> pa.FixedSizeListArray:
    values = pa.array(
        [row + axis / 100.0 for row in range(rows) for axis in range(dim)],
        type=pa.float32(),
    )
    return pa.FixedSizeListArray.from_arrays(values, dim)


dataset_uri = Path("/tmp/example.lance")
artifact_uri = Path("/tmp/example-artifact")

table = pa.table({"vector": vector_array(rows=4096, dim=16)})
lance.write_dataset(table, dataset_uri)

training = lance_cuvs.train_ivf_pq(
    dataset_uri,
    "vector",
    metric_type="L2",
    num_partitions=8,
    num_sub_vectors=4,
    sample_rate=4,
    max_iters=20,
)

artifact = lance_cuvs.build_ivf_pq_artifact(
    dataset_uri,
    "vector",
    training=training,
    artifact_uri=artifact_uri,
)

print(type(training.ivf_centroids()))
print(type(training.pq_codebook()))
print(artifact.artifact_uri)
print(artifact.files)
```

## Python API

### `lance_cuvs.train_ivf_pq(...)`

Trains an IVF_PQ model with cuVS and returns `IvfPqTrainingOutput`.
Pass `dataset_version` to train on a numeric snapshot of the branch selected
by the dataset URI. The default is the branch tip.

Key fields and methods:

- `num_partitions`
- `num_sub_vectors`
- `num_bits`
- `metric_type`
- `ivf_centroids()` -> `pyarrow.FixedSizeListArray`
- `pq_codebook()` -> `pyarrow.FixedSizeListArray`

### `lance_cuvs.build_ivf_pq_artifact(...)`

Builds a partition-local artifact from a Lance dataset and a previously trained
model, then returns `IvfPqArtifactOutput`. Pass the same `dataset_version`
used for training when building an artifact for a specific snapshot.

Key fields:

- `artifact_uri`
- `files`

`artifact_uri` must resolve to the local filesystem.

## Scope

Use `pylance-cuvs` when you want cuVS to do the expensive GPU-side training and
encoding work, but you still want Lance to own index finalization.

Do not expect this package to:

- finalize an index
- register an index in a dataset
- provide a generic Lance wrapper beyond IVF_PQ training and artifact build

## Development

List available tasks with:

```bash
just
```

Run commands inside the shared development container with:

```bash
just container-shell
```

Use `--platform linux/amd64` only when you explicitly want to match the
GitHub-hosted runner architecture:

```bash
tools/run_in_container.sh --platform linux/amd64 -- bash
```

Run the CI-equivalent CPU build locally with:

```bash
just container-python-build
```

Run the Rust quality gates locally with:

```bash
just container-rust-build
```

Build all release wheels locally with:

```bash
just container-python-release
```

Create the root development environment with:

```bash
just sync-dev
```

Run loader-only tests with:

```bash
just loader-test
```

Build the root and backend wheels with:

```bash
just build-wheels
```

Test the published root wheel in a clean environment with:

```bash
just test-loader-wheel
```

Test the local wheels on a GPU-capable machine. Build the pinned Lance
test wheel or set `LANCE_TEST_WHEEL` to an existing wheel for that commit.

```bash
just build-lance-test-wheel
just test-gpu-wheel
```

Build only the backend wheel with:

```bash
just backend-wheel
```

Build the `cu12` backend in-place with:

```bash
just backend-develop
```

Build the experimental backend against a cuVS checkout. The default commit is
cuVS `main` at `ae75e4e9a00d652f131bcbdd8b72202956b56532` (`27.2.0`). Pass
another revision to try a different commit, including an open pull request:

```bash
just cuvs-checkout
just cuvs-checkout <sha>
```

Install or build libcuvs from that same commit, then compile the backend.
`CMAKE_PREFIX_PATH` selects a local install. `LIBCUVS_USE_PYTHON=1` selects
the `libcuvs` wheel in the active environment. The wheel or install must be
the same major.minor as the checkout; the `26.2.0` wheel does not match the
default checkout. This command does not use the `26.02` RAPIDS build
environment.

This backend is the caller of the cuVS C API. When the selected checkout
changes a function it calls, update `backends/cuvs_experimental` to match that
checkout. A compile error means the caller still has the previous signature.

```bash
just sync-dev
export CMAKE_PREFIX_PATH=/path/to/cuvs/install
just experimental-develop
export LANCE_CUVS_BACKEND=experimental
export LANCE_LOG=info
```

Run the Rust formatting check with:

```bash
just rust-fmt-check
```

Run Clippy with the Python bindings enabled:

```bash
just rust-clippy
```

Run cargo check with the Python bindings enabled:

```bash
just rust-check
```

Run the wheel smoke tests end to end with:

```bash
just gpu-smoke
```

To opt into a cuVS RMM memory pool, set `LANCE_CUVS_RMM_POOL` before the
first training call to a percentage of free device memory or an
`initial,max` pair, such as `10,60`. cuVS applies the pool to the CUDA
device for the lifetime of the process. Set `LANCE_LOG` to configure
backend logging.

To read a local dataset with O_DIRECT, pass a `file+direct://` dataset URI (for
example `file+direct:///data/ds`) to `train_ivf_pq` and `build_ivf_pq_artifact`.
The backend registers the scheme itself. It affects only this backend's reads,
not the artifact it writes. It requires a Lance build that includes
`file+direct://`.

To stage more rows per bucket before the artifact writer flushes, pass
`bucket_buffer_rows` to `build_ivf_pq_artifact`. A larger value writes larger
contiguous ranges per partition, so Lance's merge reads fewer, larger ranges,
at the cost of staging memory and a longer final flush. The default keeps the
writer's own buffer size. It requires a Lance build that includes
`PartitionArtifactBuilder::with_bucket_buffer_rows`. `create_index` forwards it
as `cuvs_bucket_buffer_rows` once Lance supports that keyword.

## Repository Layout

- `python/lance_cuvs`
  - root loader package
- `backends/cuvs_26_02`
  - cuVS `26.02` source tree for the CUDA 12 backend package
- `backends/cuvs_experimental`
  - same IVF_PQ entry points, built against `third_party/cuvs` and selected
    only with `LANCE_CUVS_BACKEND=experimental`
- `backends/cuvs_26_02/src/backend.rs`
  - Lance-facing orchestration
- `backends/cuvs_26_02/src/cuda.rs`
  - CUDA / cuVS wrappers and tensor helpers
- `backends/cuvs_26_02/src/python.rs`
  - PyO3 bindings

## License

Apache License 2.0. See [LICENSE](LICENSE).
