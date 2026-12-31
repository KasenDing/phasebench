"""Storage backends for PhaseBench run artifacts (default .npz + optional native HDF5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SUPPORTED_STORAGE_BACKENDS: tuple[str, ...] = ("npz", "hdf5")
STORAGE_BACKEND_FILENAMES: dict[str, str] = {
    "npz": "data.npz",
    "hdf5": "data.h5",
}
HDF5_FORMAT_VERSION = "1"


def normalize_storage_backend(backend: str) -> str:
    """Validate and normalize a storage backend identifier."""
    normalized = str(backend).strip().lower()
    if normalized not in SUPPORTED_STORAGE_BACKENDS:
        supported = ", ".join(SUPPORTED_STORAGE_BACKENDS)
        raise ValueError(
            f"Unsupported storage backend {backend!r}; expected one of: {supported}"
        )
    return normalized


def is_hdf5_available() -> bool:
    """Return True if the optional ``h5py`` dependency can be imported."""
    try:
        import h5py  # noqa: F401
    except ImportError:
        return False
    return True


def _import_h5py() -> Any:
    """Lazily import ``h5py`` with actionable installation guidance."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "HDF5 storage backend requires 'h5py'. "
            "Install it with `pip install 'phasebench[hdf5]'` or `pip install h5py`."
        ) from exc
    return h5py


def ensure_storage_backend_available(backend: str) -> str:
    """Normalize ``backend`` and verify its runtime dependency is installed."""
    normalized = normalize_storage_backend(backend)
    if normalized == "hdf5":
        _import_h5py()
    return normalized


def infer_storage_backend(data_path: Path | str) -> str:
    """Infer the storage backend ('npz' or 'hdf5') from a persisted data file path."""
    suffix = Path(data_path).suffix.lower()
    if suffix == ".npz":
        return "npz"
    if suffix in (".h5", ".hdf5"):
        return "hdf5"
    raise ValueError(f"Unsupported run data file extension for {data_path!r}")


def _write_hdf5_dataset(
    h5_file: Any,
    h5py_mod: Any,
    key: str,
    value: Any,
    compression: str | None,
) -> None:
    arr = np.asarray(value)

    if arr.dtype.kind == "O":
        payload = json.dumps(arr.tolist(), default=str)
        if hasattr(h5py_mod, "string_dtype"):
            ds = h5_file.create_dataset(
                key,
                data=payload,
                dtype=h5py_mod.string_dtype(encoding="utf-8"),
            )
        else:
            ds = h5_file.create_dataset(key, data=payload.encode("utf-8"))
        ds.attrs["_phasebench_json"] = True
        return

    if arr.dtype.kind == "U":
        str_dtype = (
            h5py_mod.string_dtype(encoding="utf-8")
            if hasattr(h5py_mod, "string_dtype")
            else None
        )
        if arr.ndim == 0:
            text = str(arr.item())
            if str_dtype is not None:
                ds = h5_file.create_dataset(key, data=text, dtype=str_dtype)
            else:
                ds = h5_file.create_dataset(key, data=text.encode("utf-8"))
        else:
            if str_dtype is not None:
                ds = h5_file.create_dataset(key, data=arr.astype(object), dtype=str_dtype)
            else:
                ds = h5_file.create_dataset(
                    key,
                    data=np.char.encode(arr, "utf-8"),
                )
        ds.attrs["_phasebench_unicode"] = True
        return

    kwargs: dict[str, Any] = {}
    if compression is not None and arr.ndim > 0 and arr.size > 0:
        kwargs["compression"] = compression
    h5_file.create_dataset(key, data=arr, **kwargs)


def _decode_utf8_element(item: Any) -> str:
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def save_run_data(
    run_dir: Path,
    result_data: dict[str, Any],
    *,
    backend: str = "npz",
    metadata: dict[str, Any] | None = None,
    compression: str | None = "gzip",
) -> Path:
    """Persist solver ``result.data`` arrays into ``run_dir`` using ``backend``."""
    normalized = normalize_storage_backend(backend)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_path = run_dir / STORAGE_BACKEND_FILENAMES[normalized]

    if normalized == "npz":
        arrays = {key: np.asarray(value) for key, value in result_data.items()}
        np.savez_compressed(data_path, **arrays)
        return data_path

    h5py = _import_h5py()
    with h5py.File(data_path, "w") as h5f:
        h5f.attrs["phasebench_storage_backend"] = "hdf5"
        h5f.attrs["phasebench_format_version"] = HDF5_FORMAT_VERSION
        if metadata:
            for meta_key, meta_val in metadata.items():
                if meta_val is None:
                    continue
                if isinstance(meta_val, (str, int, float, bool)):
                    h5f.attrs[str(meta_key)] = meta_val
                else:
                    h5f.attrs[str(meta_key)] = json.dumps(meta_val, default=str)
        for key, value in result_data.items():
            _write_hdf5_dataset(h5f, h5py, str(key), value, compression=compression)
    return data_path


def load_run_data(data_path: Path | str) -> dict[str, np.ndarray]:
    """Load persisted run arrays from either ``.npz`` or native ``.h5``/``.hdf5``."""
    path = Path(data_path)
    backend = infer_storage_backend(path)

    if backend == "npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    h5py = _import_h5py()
    loaded: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as h5f:
        for key in h5f.keys():
            ds = h5f[key]
            raw = ds[()]
            if bool(ds.attrs.get("_phasebench_json", False)):
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                loaded[key] = np.asarray(json.loads(text))
            elif bool(ds.attrs.get("_phasebench_unicode", False)):
                if isinstance(raw, bytes):
                    loaded[key] = np.asarray(raw.decode("utf-8"))
                elif isinstance(raw, str):
                    loaded[key] = np.asarray(raw)
                else:
                    arr = np.asarray(raw)
                    if arr.ndim == 0:
                        loaded[key] = np.asarray(_decode_utf8_element(arr.item()))
                    else:
                        decoded = [_decode_utf8_element(x) for x in arr.flat]
                        loaded[key] = np.asarray(decoded, dtype=str).reshape(arr.shape)
            elif isinstance(raw, bytes):
                loaded[key] = np.asarray(raw.decode("utf-8"))
            else:
                loaded[key] = np.asarray(raw)
    return loaded
