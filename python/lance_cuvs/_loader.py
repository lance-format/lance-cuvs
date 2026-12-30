"""Backend selection for CUDA runtime-specific cuVS integrations."""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import os
import re
import site
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


@dataclass(frozen=True)
class BackendSpec:
    key: str
    module: str
    distribution: str
    runtime_distribution: str
    runtime_major: int
    runtime_minor: int
    # Automatic selection matches runtime_distribution. Off for a backend that
    # is built against a chosen cuVS checkout rather than a released wheel.
    autodetect: bool = True
    # Whether to preload librmm/libraft/libcuvs/libcuvs_c from the installed
    # RAPIDS wheels. Off when this backend must resolve its own libcuvs.
    preload_rapids_packages: bool = True


@dataclass(frozen=True)
class RuntimeSpec:
    distribution: str
    version: str


SUPPORTED_BACKENDS: dict[str, BackendSpec] = {
    "cu12": BackendSpec(
        key="cu12",
        module="lance_cuvs_backend_cu12",
        distribution="pylance-cuvs-cu12",
        runtime_distribution="libcuvs-cu12",
        runtime_major=26,
        runtime_minor=2,
    ),
    # Built against third_party/cuvs (see `just cuvs-checkout`). Never chosen
    # from the installed wheel; select it with LANCE_CUVS_BACKEND=experimental.
    "experimental": BackendSpec(
        key="experimental",
        module="lance_cuvs_backend_experimental",
        distribution="pylance-cuvs-experimental",
        runtime_distribution="",
        runtime_major=0,
        runtime_minor=0,
        autodetect=False,
        preload_rapids_packages=False,
    ),
}

_LEGACY_BACKEND_KEYS = {
    "cuvs_26_02": "cu12",
    "cuvs26_02": "cu12",
    "cuvs2602": "cu12",
}

_BACKEND: ModuleType | None = None
_PRELOAD_DONE = False


def _iter_site_roots() -> list[Path]:
    roots: list[Path] = []

    try:
        site_packages = list(site.getsitepackages())
    except AttributeError:
        site_packages = []

    user_site = site.getusersitepackages()
    if user_site:
        site_packages.append(user_site)

    for entry in site_packages:
        path = Path(entry)
        if path.is_dir():
            roots.append(path)

    return roots


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            deduped.append(path)
            seen.add(path)
    return deduped


def _runtime_library_roots() -> list[Path]:
    roots: list[Path] = []

    for site_root in _iter_site_roots():
        for package_name in ("rapids_logger", "librmm", "libraft", "libcuvs"):
            for suffix in ("lib64", "lib"):
                candidate = site_root / package_name / suffix
                if candidate.is_dir():
                    roots.append(candidate)
        for candidate in site_root.iterdir():
            if (
                candidate.is_dir()
                and candidate.name.endswith(".libs")
                and any(
                    token in candidate.name.lower()
                    for token in ("cuvs", "raft", "rmm", "rapids")
                )
            ):
                roots.append(candidate)

    return _dedupe_paths(roots)


def _cuda_library_roots() -> list[Path]:
    roots: list[Path] = []

    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        cuda_home = os.environ.get(env_name)
        if cuda_home:
            cuda_root = Path(cuda_home)
            for candidate in (
                cuda_root / "targets" / "x86_64-linux" / "lib",
                cuda_root / "lib64",
                cuda_root / "lib",
            ):
                if candidate.is_dir():
                    roots.append(candidate)

    for candidate in (
        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda-12.9/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda-12.9/lib64"),
    ):
        if candidate.is_dir():
            roots.append(candidate)

    return _dedupe_paths(roots)


def _library_candidates(root: Path, selectors: tuple[str, ...]) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    for selector in selectors:
        if any(token in selector for token in "*?["):
            matched = sorted(root.glob(selector))
        else:
            matched = [root / selector]

        for path in matched:
            if not path.is_file() or path in seen:
                continue
            candidates.append(path)
            seen.add(path)

    return candidates


def _preload_shared_libraries(include_rapids_packages: bool = True) -> None:
    global _PRELOAD_DONE
    if _PRELOAD_DONE:
        return

    candidate_groups: list[tuple[list[Path], tuple[str, ...]]] = [
        (
            _cuda_library_roots(),
            ("libcudart.so.12", "libcudart.so.12*", "libcudart.so", "libcudart.so*"),
        ),
    ]
    if include_rapids_packages:
        candidate_groups += [
            (
                _runtime_library_roots(),
                (
                    "librapids_logger.so",
                    "librapids_logger.so*",
                    "librapids_logger-*.so*",
                ),
            ),
            (_runtime_library_roots(), ("librmm.so", "librmm.so*", "librmm-*.so*")),
            (_runtime_library_roots(), ("libraft.so", "libraft.so*", "libraft-*.so*")),
            (_runtime_library_roots(), ("libcuvs.so", "libcuvs.so*", "libcuvs-*.so*")),
            (
                _runtime_library_roots(),
                ("libcuvs_c.so", "libcuvs_c.so*", "libcuvs_c-*.so*"),
            ),
        ]

    loaded: list[str] = []
    failures: list[str] = []

    for roots, selectors in candidate_groups:
        loaded_this_group = False
        for root in roots:
            for path in _library_candidates(root, selectors):
                try:
                    ctypes.CDLL(os.fspath(path), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(os.fspath(path))
                    loaded_this_group = True
                    break
                except OSError as exc:
                    failures.append(f"{path}: {exc}")

            if loaded_this_group:
                break

    _PRELOAD_DONE = True
    if not loaded and failures:
        raise ImportError(
            "Failed to preload required cuVS shared libraries. "
            + " | ".join(failures[:8])
        )


def _supported_backend_summary() -> str:
    parts: list[str] = []
    for spec in sorted(SUPPORTED_BACKENDS.values(), key=lambda item: item.key):
        if spec.autodetect:
            parts.append(
                f"{spec.key} ({spec.runtime_distribution} {spec.runtime_major}.{spec.runtime_minor:02d})"
            )
        else:
            parts.append(f"{spec.key} (manual)")
    return ", ".join(parts)


def _normalize_backend_key(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    for prefix in (
        "pylance_cuvs_backend_",
        "lance_cuvs_backend_",
        "pylance_cuvs_",
    ):
        if normalized.startswith(prefix):
            normalized = normalized.removeprefix(prefix)
            break

    if normalized in SUPPORTED_BACKENDS:
        return normalized
    if normalized in _LEGACY_BACKEND_KEYS:
        return _LEGACY_BACKEND_KEYS[normalized]

    match = re.fullmatch(r"cu(\d+)", normalized)
    if match:
        return f"cu{int(match.group(1))}"

    supported = _supported_backend_summary()
    raise ImportError(
        f"Unsupported LANCE_CUVS_BACKEND={value!r}. Supported backends: {supported}"
    )


def detect_cuvs_runtime() -> RuntimeSpec | None:
    for distribution in ("libcuvs-cu13", "libcuvs-cu12", "libcuvs", "cuvs"):
        try:
            return RuntimeSpec(
                distribution=distribution,
                version=importlib.metadata.version(distribution),
            )
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def backend_key_for_runtime(runtime: RuntimeSpec) -> str:
    for key, spec in SUPPORTED_BACKENDS.items():
        if spec.autodetect and runtime.distribution == spec.runtime_distribution:
            return key

    if runtime.distribution in {"libcuvs", "cuvs"}:
        raise ImportError(
            f"Detected cuVS runtime package {runtime.distribution}=={runtime.version}, "
            "but its CUDA runtime line is ambiguous. Install a runtime-specific "
            "package such as libcuvs-cu12, or set LANCE_CUVS_BACKEND explicitly."
        )

    supported = _supported_backend_summary()
    raise ImportError(
        f"Detected cuVS runtime package {runtime.distribution}=={runtime.version}, "
        f"but no pylance-cuvs backend is available for it. Supported backends: {supported}"
    )


def resolve_backend() -> BackendSpec:
    override = os.environ.get("LANCE_CUVS_BACKEND")
    if override:
        return SUPPORTED_BACKENDS[_normalize_backend_key(override)]

    runtime = detect_cuvs_runtime()
    if runtime is None:
        supported = _supported_backend_summary()
        raise ImportError(
            "Unable to detect an installed cuVS runtime. Install a supported "
            "libcuvs Python package and matching pylance-cuvs backend, or set "
            f"LANCE_CUVS_BACKEND explicitly. Supported backends: {supported}"
        )

    return SUPPORTED_BACKENDS[backend_key_for_runtime(runtime)]


def load_backend() -> ModuleType:
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND

    spec = resolve_backend()
    _preload_shared_libraries(include_rapids_packages=spec.preload_rapids_packages)

    try:
        _BACKEND = importlib.import_module(spec.module)
    except ModuleNotFoundError as exc:
        if exc.name == spec.module:
            raise ImportError(
                f"Detected CUDA backend {spec.key}, but Python package "
                f"{spec.distribution!r} is not installed."
            ) from exc
        raise

    return _BACKEND
