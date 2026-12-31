"""Storage backends for PhaseBench run artifacts (default .npz + optional native HDF5).

This module provides a single save/load interface so callers (the experiment
runner, CLI commands, and figure recipes) do not need to care whether a run's
numerical arrays were saved as a compressed NumPy archive (``data.npz``) or an
HDF5 file (``data.h5``).
"""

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
    """Validate and normalize a storage backend identifier.

    Args:
        backend: User-supplied backend string (for example, ``"NPZ"`` or ``"hdf5"``).

    Returns:
        Lowercase canonical backend name (``"npz"`` or ``"hdf5"``).

    Raises:
        ValueError: If ``backend`` is not in ``SUPPORTED_STORAGE_BACKENDS``.
    """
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
    """Lazily import ``h5py`` and raise a clear installation hint if missing."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "HDF5 storage backend requires 'h5py'. "
            "Install it with `pip install 'phasebench[hdf5]'` or `pip install h5py`."
        ) from exc
    return h5py


def ensure_storage_backend_available(backend: str) -> str:
    """Normalize ``backend`` and verify its runtime dependency is installed.

    Args:
        backend: Requested storage backend name (``"npz"`` or ``"hdf5"``).

    Returns:
        Normalized backend name if all dependencies are present.

    Raises:
        ValueError: If the backend name is unsupported.
        ImportError: If ``"hdf5"`` is requested without ``h5py`` installed.
    """
    normalized = normalize_storage_backend(backend)
    if normalized == "hdf5":
        _import_h5py()
    return normalized


def infer_storage_backend(data_path: Path | str) -> str:
    """Infer the storage backend (``"npz"`` or ``"hdf5"``) from a file extension.

    Args:
        data_path: Path to a persisted run artifact file.

    Returns:
        ``"npz"`` for ``.npz`` files, or ``"hdf5"`` for ``.h5`` / ``.hdf5`` files.

    Raises:
        ValueError: If the file extension is not recognized.
    """
    suffix = Path(data_path).suffix.lower()
    if suffix == ".npz":
        return "npz"
    if suffix in (".h5", ".hdf5"):
        return "hdf5"
    raise ValueError(f"Unsupported run data file extension for {data_path!r}")


def _write_hdf5_dataset(
    h5_file: Any,
    h5py_module: Any,
    dataset_name: str,
    value: Any,
    compression: str | None,
) -> None:
    """Write a single array, string, or Python object into an open HDF5 file.

    HDF5 natively stores fixed-width numeric arrays, but does not directly
    support arbitrary Python object arrays or NumPy Unicode (``dtype.kind == "U"``)
    arrays. We therefore handle three explicit cases:
      1. Object arrays (``"O"``): serialize as UTF-8 JSON and mark ``_phasebench_json``.
      2. Unicode strings (``"U"``): store as UTF-8 string datasets and mark ``_phasebench_unicode``.
      3. Standard numeric/boolean arrays: write directly, enabling compression only
         for non-empty arrays with ``ndim > 0`` (HDF5 forbids compressing 0-D scalars).
    """
    array = np.asarray(value)

    # Case 1: Arbitrary Python object arrays are preserved via JSON encoding.
    if array.dtype.kind == "O":
        payload = json.dumps(array.tolist(), default=str)
        if hasattr(h5py_module, "string_dtype"):
            dataset = h5_file.create_dataset(
                dataset_name,
                data=payload,
                dtype=h5py_module.string_dtype(encoding="utf-8"),
            )
        else:
            dataset = h5_file.create_dataset(dataset_name, data=payload.encode("utf-8"))
        dataset.attrs["_phasebench_json"] = True
        return

    # Case 2: NumPy Unicode scalars and arrays are converted to UTF-8 for HDF5 compatibility.
    if array.dtype.kind == "U":
        utf8_dtype = (
            h5py_module.string_dtype(encoding="utf-8")
            if hasattr(h5py_module, "string_dtype")
            else None
        )
        if array.ndim == 0:
            scalar_text = str(array.item())
            if utf8_dtype is not None:
                dataset = h5_file.create_dataset(dataset_name, data=scalar_text, dtype=utf8_dtype)
            else:
                dataset = h5_file.create_dataset(dataset_name, data=scalar_text.encode("utf-8"))
        else:
            if utf8_dtype is not None:
                dataset = h5_file.create_dataset(
                    dataset_name,
                    data=array.astype(object),
                    dtype=utf8_dtype,
                )
            else:
                dataset = h5_file.create_dataset(
                    dataset_name,
                    data=np.char.encode(array, "utf-8"),
                )
        dataset.attrs["_phasebench_unicode"] = True
        return

    # Case 3: Numeric or boolean arrays. Only non-empty arrays with ndim > 0 accept compression.
    dataset_options: dict[str, Any] = {}
    if compression is not None and array.ndim > 0 and array.size > 0:
        dataset_options["compression"] = compression
    h5_file.create_dataset(dataset_name, data=array, **dataset_options)


def _decode_utf8_element(item: Any) -> str:
    """Convert a raw HDF5 string or byte element into a Python ``str``."""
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
    """Persist solver ``result.data`` arrays into ``run_dir`` using ``backend``.

    Args:
        run_dir: Output directory for the run (created automatically if absent).
        result_data: Mapping from array names to NumPy arrays or scalar values.
        backend: Storage format, either ``"npz"`` (default) or ``"hdf5"``.
        metadata: Optional provenance metadata attached as root HDF5 attributes.
        compression: Compression filter for HDF5 numeric datasets (default ``"gzip"``).

    Returns:
        Path to the newly written ``data.npz`` or ``data.h5`` file.
    """
    normalized = normalize_storage_backend(backend)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_path = run_dir / STORAGE_BACKEND_FILENAMES[normalized]

    if normalized == "npz":
        arrays = {key: np.asarray(value) for key, value in result_data.items()}
        np.savez_compressed(data_path, **arrays)
        return data_path

    h5py_module = _import_h5py()
    with h5py_module.File(data_path, "w") as h5_file:
        h5_file.attrs["phasebench_storage_backend"] = "hdf5"
        h5_file.attrs["phasebench_format_version"] = HDF5_FORMAT_VERSION
        if metadata:
            for metadata_key, metadata_value in metadata.items():
                if metadata_value is None:
                    continue
                if isinstance(metadata_value, (str, int, float, bool)):
                    h5_file.attrs[str(metadata_key)] = metadata_value
                else:
                    h5_file.attrs[str(metadata_key)] = json.dumps(metadata_value, default=str)
        for dataset_name, value in result_data.items():
            _write_hdf5_dataset(
                h5_file,
                h5py_module,
                str(dataset_name),
                value,
                compression=compression,
            )
    return data_path


def load_run_data(data_path: Path | str) -> dict[str, np.ndarray]:
    """Load persisted run arrays from either ``.npz`` or native ``.h5`` / ``.hdf5``.

    Args:
        data_path: Path to an existing ``data.npz`` or ``data.h5`` artifact file.

    Returns:
        Dictionary mapping each dataset key to its restored ``numpy.ndarray``.

    Note:
        For ``.npz`` archives, ``allow_pickle=False`` is enforced to prevent
        arbitrary code execution when loading untrusted files.
    """
    path = Path(data_path)
    backend = infer_storage_backend(path)

    if backend == "npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    h5py_module = _import_h5py()
    loaded: dict[str, np.ndarray] = {}
    with h5py_module.File(path, "r") as h5_file:
        for dataset_name in h5_file.keys():
            dataset = h5_file[dataset_name]
            raw_value = dataset[()]
            if bool(dataset.attrs.get("_phasebench_json", False)):
                json_text = raw_value.decode("utf-8") if isinstance(raw_value, bytes) else str(raw_value)
                loaded[dataset_name] = np.asarray(json.loads(json_text))
            elif bool(dataset.attrs.get("_phasebench_unicode", False)):
                if isinstance(raw_value, bytes):
                    loaded[dataset_name] = np.asarray(raw_value.decode("utf-8"))
                elif isinstance(raw_value, str):
                    loaded[dataset_name] = np.asarray(raw_value)
                else:
                    array = np.asarray(raw_value)
                    if array.ndim == 0:
                        loaded[dataset_name] = np.asarray(_decode_utf8_element(array.item()))
                    else:
                        decoded_items = [_decode_utf8_element(item) for item in array.flat]
                        loaded[dataset_name] = np.asarray(decoded_items, dtype=str).reshape(array.shape)
            elif isinstance(raw_value, bytes):
                loaded[dataset_name] = np.asarray(raw_value.decode("utf-8"))
            else:
                loaded[dataset_name] = np.asarray(raw_value)
    return loaded
