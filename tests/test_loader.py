# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

from pathlib import Path
import types

import pytest

from lance_cuvs import _loader


def test_backend_key_for_runtime() -> None:
    runtime = _loader.RuntimeSpec(distribution="libcuvs-cu12", version="26.2.0")
    assert _loader.backend_key_for_runtime(runtime) == "cu12"


def test_normalize_backend_override() -> None:
    assert _loader._normalize_backend_key("cu12") == "cu12"
    assert _loader._normalize_backend_key("pylance-cuvs-cu12") == "cu12"
    assert _loader._normalize_backend_key("lance-cuvs-backend-cuvs-26-02") == "cu12"
    assert _loader._normalize_backend_key("cuvs-26-02") == "cu12"
    assert _loader._normalize_backend_key("cuvs_26_02") == "cu12"


def test_resolve_backend_from_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANCE_CUVS_BACKEND", raising=False)
    monkeypatch.setattr(
        _loader,
        "detect_cuvs_runtime",
        lambda: _loader.RuntimeSpec(distribution="libcuvs-cu12", version="26.2.0"),
    )

    spec = _loader.resolve_backend()

    assert spec.key == "cu12"
    assert spec.module == "lance_cuvs_backend_cu12"


def test_unsupported_runtime_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LANCE_CUVS_BACKEND", raising=False)
    monkeypatch.setattr(
        _loader,
        "detect_cuvs_runtime",
        lambda: _loader.RuntimeSpec(distribution="libcuvs-cu13", version="26.2.0"),
    )

    with pytest.raises(ImportError, match="no pylance-cuvs backend"):
        _loader.resolve_backend()


def test_load_backend_imports_selected_module(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = types.SimpleNamespace(
        IvfPqArtifactOutput=object,
        IvfPqTrainingOutput=object,
        build_ivf_pq_artifact=lambda *args, **kwargs: (args, kwargs),
        train_ivf_pq=lambda *args, **kwargs: (args, kwargs),
    )

    monkeypatch.setenv("LANCE_CUVS_BACKEND", "cu12")
    monkeypatch.setattr(_loader, "_BACKEND", None)
    monkeypatch.setattr(
        _loader,
        "_preload_shared_libraries",
        lambda include_rapids_packages=True: None,
    )
    monkeypatch.setattr(_loader.importlib, "import_module", lambda name: backend)

    loaded = _loader.load_backend()

    assert loaded is backend


def test_preload_shared_libraries_prefers_first_matching_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    for root in (first, second):
        for name in (
            "libcudart.so.12",
            "librapids_logger.so",
            "librmm.so",
            "libraft.so",
            "libcuvs.so",
            "libcuvs_c.so",
        ):
            (root / name).write_bytes(b"")

    calls: list[str] = []

    def fake_cdll(path: str, *, mode: int) -> object:
        calls.append(path)
        return object()

    monkeypatch.setattr(_loader, "_PRELOAD_DONE", False)
    monkeypatch.setattr(_loader, "_cuda_library_roots", lambda: [first, second])
    monkeypatch.setattr(_loader, "_runtime_library_roots", lambda: [first, second])
    monkeypatch.setattr(_loader.ctypes, "CDLL", fake_cdll)

    _loader._preload_shared_libraries()

    assert calls == [
        str(first / "libcudart.so.12"),
        str(first / "librapids_logger.so"),
        str(first / "librmm.so"),
        str(first / "libraft.so"),
        str(first / "libcuvs.so"),
        str(first / "libcuvs_c.so"),
    ]


def test_experimental_override_is_manual() -> None:
    assert _loader._normalize_backend_key("experimental") == "experimental"
    assert _loader._normalize_backend_key("pylance-cuvs-experimental") == "experimental"
    spec = _loader.SUPPORTED_BACKENDS["experimental"]
    assert spec.module == "lance_cuvs_backend_experimental"
    assert spec.autodetect is False
    assert spec.preload_rapids_packages is False


def test_experimental_override_selects_experimental_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANCE_CUVS_BACKEND", "experimental")
    monkeypatch.setattr(
        _loader,
        "detect_cuvs_runtime",
        lambda: _loader.RuntimeSpec(distribution="libcuvs-cu12", version="26.2.0"),
    )

    spec = _loader.resolve_backend()

    assert spec.key == "experimental"
    assert spec.module == "lance_cuvs_backend_experimental"


def test_load_backend_imports_experimental_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = types.SimpleNamespace()
    seen: dict[str, object] = {}

    def fake_import(name: str) -> types.SimpleNamespace:
        seen["module"] = name
        return backend

    def fake_preload(include_rapids_packages: bool = True) -> None:
        seen["preload_rapids"] = include_rapids_packages

    monkeypatch.setenv("LANCE_CUVS_BACKEND", "experimental")
    monkeypatch.setattr(_loader, "_BACKEND", None)
    monkeypatch.setattr(_loader, "_preload_shared_libraries", fake_preload)
    monkeypatch.setattr(_loader.importlib, "import_module", fake_import)

    loaded = _loader.load_backend()

    assert loaded is backend
    assert seen["module"] == "lance_cuvs_backend_experimental"
    assert seen["preload_rapids"] is False


def test_installed_runtime_does_not_select_experimental(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANCE_CUVS_BACKEND", raising=False)
    monkeypatch.setattr(
        _loader,
        "detect_cuvs_runtime",
        lambda: _loader.RuntimeSpec(distribution="libcuvs-cu12", version="26.2.0"),
    )

    spec = _loader.resolve_backend()

    assert spec.key == "cu12"


def test_preload_skips_rapids_wheels_for_experimental(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "libs"
    root.mkdir()
    for name in (
        "libcudart.so.12",
        "librapids_logger.so",
        "librmm.so",
        "libraft.so",
        "libcuvs.so",
        "libcuvs_c.so",
    ):
        (root / name).write_bytes(b"")

    calls: list[str] = []

    def fake_cdll(path: str, *, mode: int) -> object:
        calls.append(path)
        return object()

    monkeypatch.setattr(_loader, "_PRELOAD_DONE", False)
    monkeypatch.setattr(_loader, "_cuda_library_roots", lambda: [root])
    monkeypatch.setattr(_loader, "_runtime_library_roots", lambda: [root])
    monkeypatch.setattr(_loader.ctypes, "CDLL", fake_cdll)

    _loader._preload_shared_libraries(include_rapids_packages=False)

    assert calls == [str(root / "libcudart.so.12")]
