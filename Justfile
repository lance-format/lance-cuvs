set shell := ["bash", "-euo", "pipefail", "-c"]

root := justfile_directory()
uv_project := "uv run --project '" + root + "' --no-sync"
cmake_cmd := uv_project + " python -c 'import shutil; print(shutil.which(\"cmake\") or \"\")'"
rapids_env := "export CMAKE=\"$(" + cmake_cmd + ")\"; eval \"$(" + uv_project + " python tools/rapids_env.py --format shell)\""
dist_dir := root + "/dist"
backend_wheel_compatibility := "manylinux_2_28"

default:
  @just --list

apply-release-version tag:
  {{uv_project}} python tools/apply_release_version.py --tag {{tag}}

show-release-version tag:
  {{uv_project}} python tools/apply_release_version.py --tag {{tag}} --dry-run

sync-dev:
  uv sync --locked --group dev

sync-dev-no-project:
  uv sync --locked --group dev --no-install-project

loader-test: sync-dev
  {{uv_project}} pytest -q tests/test_loader.py

backend-wheel: sync-dev
  rm -rf dist
  mkdir -p dist
  {{rapids_env}} && cd backends/cuvs_26_02 && {{uv_project}} maturin build --release --locked --compatibility {{backend_wheel_compatibility}} --auditwheel skip --out ../../dist

backend-develop: sync-dev
  {{rapids_env}} && cd backends/cuvs_26_02 && {{uv_project}} maturin develop --release --locked

# Default cuVS commit for the experimental backend. Override with
# `just cuvs-checkout <rev>`.
cuvs_pin := "ae75e4e9a00d652f131bcbdd8b72202956b56532"

# Clone or update third_party/cuvs to a commit. The experimental backend's
# cuvs-sys path dependency points at this checkout.
cuvs-checkout rev=cuvs_pin:
  #!/usr/bin/env bash
  set -euo pipefail
  dest="{{root}}/third_party/cuvs"
  mkdir -p "{{root}}/third_party"
  if [[ ! -d "$dest/.git" ]]; then
    git init "$dest"
    git -C "$dest" remote add origin https://github.com/rapidsai/cuvs.git
  fi
  git -C "$dest" fetch --depth 1 origin {{rev}}
  git -C "$dest" checkout --detach FETCH_HEAD

# Build the experimental backend against third_party/cuvs. Point
# CMAKE_PREFIX_PATH at a libcuvs install of that same commit, or set
# LIBCUVS_USE_PYTHON=1 for a wheel of the same major.minor. This does not
# source the 26.02 rapids env.
experimental-develop: cuvs-checkout
  cd backends/cuvs_experimental && {{uv_project}} maturin develop --release --locked

build-wheels: sync-dev
  rm -rf dist
  mkdir -p dist
  {{uv_project}} python -m py_compile \
    python/lance_cuvs/__init__.py \
    python/lance_cuvs/_loader.py \
    backends/cuvs_26_02/python/lance_cuvs_backend_cu12/__init__.py
  uv build --wheel --out-dir dist
  {{rapids_env}} && cd backends/cuvs_26_02 && {{uv_project}} maturin build --release --locked --compatibility {{backend_wheel_compatibility}} --auditwheel skip --out ../../dist

python-build: build-wheels test-loader-wheel
  @:

python-release: build-wheels
  @:

rust-fmt-check:
  cargo fmt --manifest-path backends/cuvs_26_02/Cargo.toml --all --check

rust-clippy: sync-dev-no-project
  {{rapids_env}} && cargo clippy --manifest-path backends/cuvs_26_02/Cargo.toml --locked --all-targets --features python -- -D warnings

rust-check: sync-dev-no-project
  {{rapids_env}} && cargo check --manifest-path backends/cuvs_26_02/Cargo.toml --locked --all-targets --features python

rust-build: rust-fmt-check rust-clippy rust-check
  @:

test-loader-wheel:
  @root_wheel="$(find '{{dist_dir}}' -maxdepth 1 -type f -name 'pylance_cuvs-*.whl' | head -n 1)"; \
  test -n "$root_wheel"; \
  tmpdir="$(mktemp -d)"; \
  trap 'rm -rf "$tmpdir"' EXIT; \
  uv venv --python 3.12 "$tmpdir/venv"; \
  uv pip install --python "$tmpdir/venv/bin/python" pytest "$root_wheel"; \
  "$tmpdir/venv/bin/python" -m pytest -q tests/test_loader.py

# Build the Python delegate against the same Lance revision as the Rust backend.
build-lance-test-wheel:
  #!/usr/bin/env bash
  set -euo pipefail
  uv python install 3.12
  lance_source="$(mktemp -d)"
  trap 'rm -rf "$lance_source"' EXIT
  read -r lance_repo lance_rev < <(uv run --no-project --python 3.12 python -c 'import tomllib; lance = tomllib.load(open("backends/cuvs_26_02/Cargo.toml", "rb"))["dependencies"]["lance"]; print(lance["git"], lance["rev"])')
  git -C "$lance_source" init --quiet
  git -C "$lance_source" fetch --depth 1 "$lance_repo" "$lance_rev"
  git -C "$lance_source" checkout --quiet --detach "$lance_rev"
  MATURIN_PEP517_ARGS="--locked --profile ci --compatibility off" CARGO_PROFILE_CI_DEBUG=0 \
    uv build --python 3.12 --wheel "$lance_source/python" --out-dir '{{dist_dir}}/lance-test'

test-gpu-wheel:
  @root_wheel="$(find '{{dist_dir}}' -maxdepth 1 -type f -name 'pylance_cuvs-*.whl' | head -n 1)"; \
  backend_wheel="$(find '{{dist_dir}}' -maxdepth 1 -type f -name 'pylance_cuvs_cu12-*.whl' | head -n 1)"; \
  test -n "$root_wheel"; \
  test -n "$backend_wheel"; \
  lance_wheel="${LANCE_TEST_WHEEL:-$(find '{{dist_dir}}/lance-test' -maxdepth 1 -type f -name 'pylance-*.whl' -print -quit)}"; \
  test -f "$lance_wheel"; \
  tmpdir="$(mktemp -d)"; \
  trap 'rm -rf "$tmpdir"' EXIT; \
  uv venv --python 3.12 "$tmpdir/venv"; \
  uv pip install --python "$tmpdir/venv/bin/python" \
    pytest numpy \
    "$lance_wheel" \
    libcuvs-cu12==26.2.0 \
    "$root_wheel" \
    "$backend_wheel"; \
  LANCE_CUVS_REQUIRE_GPU="${LANCE_CUVS_REQUIRE_GPU:-1}" "$tmpdir/venv/bin/python" -m pytest -q -s tests/test_smoke.py

gpu-smoke: build-wheels build-lance-test-wheel test-gpu-wheel
  @:

container-shell:
  tools/run_in_container.sh -- bash

container-python-build:
  tools/run_in_container.sh -- just python-build

container-rust-build:
  tools/run_in_container.sh -- just rust-build

container-python-release:
  tools/run_in_container.sh -- just python-release

container-gpu-smoke:
  tools/run_in_container.sh --gpu -- just gpu-smoke

container-backend-wheel:
  tools/run_in_container.sh -- just backend-wheel
