"""Unit tests for the optional native HDF5 storage backend and .npz coexistence."""

from __future__ import annotations

import json
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from phasebench import cli
from phasebench.agent.mcp_server import dispatch_tool
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.core.storage import (
    infer_storage_backend,
    is_hdf5_available,
    load_run_data,
    normalize_storage_backend,
    save_run_data,
)


def _build_fake_h5py_module() -> types.ModuleType:
    """Create a file-backed h5py test double enforcing real h5py constraints."""

    class _StringDtype:
        def __init__(self, encoding: str = "utf-8") -> None:
            self.encoding = encoding

    class _FakeDataset:
        def __init__(self, data: Any, attrs: dict[str, Any] | None = None) -> None:
            self._data = data
            self.attrs: dict[str, Any] = dict(attrs or {})

        def __getitem__(self, key: Any) -> Any:
            if key == ():
                return self._data
            return self._data[key]

    class _FakeFile:
        def __init__(self, path: Path | str, mode: str = "r") -> None:
            self._path = Path(path)
            self._mode = mode
            self.attrs: dict[str, Any] = {}
            self._datasets: dict[str, _FakeDataset] = {}
            if mode == "r":
                payload = pickle.loads(self._path.read_bytes())
                self.attrs = dict(payload["attrs"])
                for k, (val, d_attrs) in payload["datasets"].items():
                    self._datasets[k] = _FakeDataset(val, d_attrs)

        def create_dataset(
            self,
            name: str,
            data: Any,
            dtype: Any = None,
            compression: str | None = None,
        ) -> _FakeDataset:
            if isinstance(dtype, _StringDtype):
                if isinstance(data, str):
                    stored: Any = data.encode(dtype.encoding)
                else:
                    arr = np.asarray(data, dtype=object)
                    stored = np.asarray(
                        [str(x).encode(dtype.encoding) for x in arr.flat],
                        dtype=object,
                    ).reshape(arr.shape)
                ds = _FakeDataset(stored)
                self._datasets[name] = ds
                return ds

            arr = np.asarray(data)
            if arr.dtype.kind == "U":
                raise TypeError("No conversion path for dtype: dtype('<U')")
            if compression is not None and arr.ndim == 0:
                raise TypeError("Scalar datasets don't support chunk/filter options")
            ds = _FakeDataset(arr.copy())
            if compression is not None:
                ds.attrs["_test_compression"] = compression
            self._datasets[name] = ds
            return ds

        def keys(self) -> list[str]:
            return list(self._datasets.keys())

        def __getitem__(self, key: str) -> _FakeDataset:
            return self._datasets[key]

        def __enter__(self) -> _FakeFile:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            if self._mode in ("w", "a"):
                payload = {
                    "attrs": dict(self.attrs),
                    "datasets": {
                        k: (ds._data, dict(ds.attrs))
                        for k, ds in self._datasets.items()
                    },
                }
                self._path.write_bytes(pickle.dumps(payload))

    mod = types.ModuleType("h5py")
    mod.File = _FakeFile  # type: ignore[attr-defined]
    mod.string_dtype = lambda encoding="utf-8": _StringDtype(encoding=encoding)  # type: ignore[attr-defined]
    return mod


@pytest.fixture()
def h5py_env(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Use real h5py when installed, otherwise inject the constraint-checked test double."""
    if is_hdf5_available():
        import h5py

        return h5py
    fake = _build_fake_h5py_module()
    monkeypatch.setitem(sys.modules, "h5py", fake)
    return fake


def _write_minimal_spec(path: Path, *, with_sweep: bool = False) -> Path:
    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "hdf5_storage_smoke",
        "domain": "quantum",
        "solver": "quantum.tdse_1d_split_step",
        "physics": {
            "hbar": 1.0,
            "mass": 1.0,
            "potential_type": "barrier",
            "x0": -20.0,
            "sigma0": 3.0,
            "k0": 2.0,
            "barrier_center": 0.0,
            "barrier_width": 2.0,
            "barrier_height": 2.2,
            "cap_width": 8.0,
            "cap_strength": 0.0,
        },
        "compute_profiles": {
            "web_preview": {
                "nx": 128,
                "x_min": -50.0,
                "x_max": 50.0,
                "dt": 0.02,
                "n_steps": 40,
                "record_every": 20,
            },
            "paper_grade": {
                "nx": 128,
                "x_min": -50.0,
                "x_max": 50.0,
                "dt": 0.02,
                "n_steps": 40,
                "record_every": 20,
            },
        },
        "seed": 7,
        "audit_thresholds": {"max_norm_error": 1.0e-6, "max_energy_drift": 1.0e-2},
        "observables": [{"name": "quantum.transmission_coeff", "params": {"x_split": 4.0}}],
    }
    if with_sweep:
        spec["sweep"] = {"physics.barrier_height": [3.5, 4.5]}
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return path


def test_normalize_and_infer_storage_backend() -> None:
    assert normalize_storage_backend("NPZ") == "npz"
    assert normalize_storage_backend(" hdf5 ") == "hdf5"
    assert infer_storage_backend("runs/abc/data.npz") == "npz"
    assert infer_storage_backend("runs/abc/data.h5") == "hdf5"
    assert infer_storage_backend("runs/abc/data.hdf5") == "hdf5"

    with pytest.raises(ValueError, match="Unsupported storage backend"):
        normalize_storage_backend("parquet")
    with pytest.raises(ValueError, match="Unsupported run data file extension"):
        infer_storage_backend("runs/abc/data.csv")


def test_hdf5_missing_dependency_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)
    assert is_hdf5_available() is False

    with pytest.raises(ImportError, match="phasebench\\[hdf5\\]"):
        DefaultExperimentRunner(runs_dir=tmp_path / "runs", storage_backend="hdf5")

    with pytest.raises(ImportError, match="phasebench\\[hdf5\\]"):
        save_run_data(tmp_path / "r1", {"x": np.array([1.0])}, backend="hdf5")

    with pytest.raises(ImportError, match="phasebench\\[hdf5\\]"):
        load_run_data(tmp_path / "r1" / "data.h5")


def test_hdf5_save_and_load_roundtrip_all_dtypes(h5py_env: Any, tmp_path: Path) -> None:
    payload = {
        "real_arr": np.linspace(0.0, 1.0, 16, dtype=np.float64),
        "complex_arr": np.array([1.0 + 2.0j, -0.5 + 0.25j], dtype=np.complex128),
        "scalar_float": np.float64(3.14159),
        "scalar_int": 42,
        "empty_arr": np.array([], dtype=np.float64),
        "bool_mask": np.array([True, False, True], dtype=bool),
        "label": "floquet_ness",
        "labels": np.array(["alpha", "beta", "gamma"]),
    }
    meta = {
        "run_id": "test-run-001",
        "solver": "quantum.tdse_1d",
        "profile": "web_preview",
        "arxiv_doi": None,
    }
    data_path = save_run_data(tmp_path / "run_h5", payload, backend="hdf5", metadata=meta)
    assert data_path.name == "data.h5"
    assert data_path.is_file()

    with h5py_env.File(data_path, "r") as h5f:
        assert h5f.attrs["phasebench_storage_backend"] == "hdf5"
        assert h5f.attrs["phasebench_format_version"] == "1"
        assert h5f.attrs["run_id"] == "test-run-001"
        assert "arxiv_doi" not in h5f.attrs

    loaded = load_run_data(data_path)
    np.testing.assert_allclose(loaded["real_arr"], payload["real_arr"])
    np.testing.assert_allclose(loaded["complex_arr"], payload["complex_arr"])
    assert float(loaded["scalar_float"]) == pytest.approx(3.14159)
    assert int(loaded["scalar_int"]) == 42
    assert loaded["empty_arr"].shape == (0,)
    np.testing.assert_array_equal(loaded["bool_mask"], payload["bool_mask"])
    assert str(loaded["label"]) == "floquet_ness"
    np.testing.assert_array_equal(loaded["labels"], payload["labels"])


def test_default_npz_and_hdf5_parallel_coexistence(h5py_env: Any, tmp_path: Path) -> None:
    spec_path = _write_minimal_spec(tmp_path / "experiment.yaml")
    runs_dir = tmp_path / "runs"

    npz_runner = DefaultExperimentRunner(runs_dir=runs_dir)
    assert npz_runner.storage_backend == "npz"
    art_npz = npz_runner.run_single(spec_path, profile="web_preview")
    assert art_npz.data_h5_path.name == "data.npz"

    h5_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="hdf5")
    assert h5_runner.storage_backend == "hdf5"
    art_h5 = h5_runner.run_single(spec_path, profile="web_preview")
    assert art_h5.data_h5_path.name == "data.h5"

    data_npz = load_run_data(art_npz.data_h5_path)
    data_h5 = load_run_data(art_h5.data_h5_path)
    assert set(data_npz.keys()) == set(data_h5.keys())
    for key in data_npz:
        np.testing.assert_allclose(data_npz[key], data_h5[key])

    assert art_npz.observables["quantum.transmission_coeff"].value == pytest.approx(
        art_h5.observables["quantum.transmission_coeff"].value
    )

    entries = [
        json.loads(line)
        for line in (runs_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [e["storage_backend"] for e in entries] == ["npz", "hdf5"]


def test_sweep_resume_cache_isolated_between_npz_and_hdf5(
    h5py_env: Any,
    tmp_path: Path,
) -> None:
    spec_path = _write_minimal_spec(tmp_path / "sweep.yaml", with_sweep=True)
    runs_dir = tmp_path / "runs"

    npz_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="npz")
    first_npz = npz_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert npz_runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}
    assert all(a.data_h5_path.suffix == ".npz" for a in first_npz)

    h5_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="hdf5")
    first_h5 = h5_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert h5_runner.last_sweep_stats == {"total": 2, "cached": 0, "executed": 2}
    assert all(a.data_h5_path.suffix == ".h5" for a in first_h5)

    second_h5 = h5_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert h5_runner.last_sweep_stats == {"total": 2, "cached": 2, "executed": 0}
    assert [a.run_id for a in second_h5] == [a.run_id for a in first_h5]

    second_npz = npz_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert npz_runner.last_sweep_stats == {"total": 2, "cached": 2, "executed": 0}
    assert [a.run_id for a in second_npz] == [a.run_id for a in first_npz]


def test_legacy_ledger_entry_without_storage_backend_field(
    h5py_env: Any,
    tmp_path: Path,
) -> None:
    spec_path = _write_minimal_spec(tmp_path / "legacy.yaml")
    runs_dir = tmp_path / "runs"

    npz_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="npz")
    art = npz_runner.run_single(spec_path, profile="web_preview")

    # Simulate a pre-HDF5 ledger entry lacking the "storage_backend" field.
    ledger_path = runs_dir / "ledger.jsonl"
    entry = json.loads(ledger_path.read_text(encoding="utf-8").strip())
    entry.pop("storage_backend", None)
    ledger_path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    # NPZ sweep must still hit the legacy .npz entry.
    resumed_npz = npz_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert npz_runner.last_sweep_stats == {"total": 1, "cached": 1, "executed": 0}
    assert resumed_npz[0].run_id == art.run_id

    # HDF5 sweep must NOT reuse the legacy .npz entry.
    h5_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="hdf5")
    fresh_h5 = h5_runner.run_sweep(spec_path, max_workers=1, profile="web_preview")
    assert h5_runner.last_sweep_stats == {"total": 1, "cached": 0, "executed": 1}
    assert fresh_h5[0].data_h5_path.suffix == ".h5"


def test_cli_run_with_storage_flag(h5py_env: Any, tmp_path: Path) -> None:
    spec_path = _write_minimal_spec(tmp_path / "cli_spec.yaml")
    runs_dir = tmp_path / "runs"

    rc = cli.main(
        [
            "run",
            str(spec_path),
            "--profile",
            "web_preview",
            "--runs-dir",
            str(runs_dir),
            "--storage",
            "hdf5",
        ]
    )
    assert rc == 0
    h5_files = list(runs_dir.glob("*/data.h5"))
    assert len(h5_files) == 1
    assert "x" in load_run_data(h5_files[0])


def test_mcp_run_single_and_inspect_ledger_hdf5(h5py_env: Any, tmp_path: Path) -> None:
    spec_path = _write_minimal_spec(tmp_path / "mcp_spec.yaml")
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)

    res = dispatch_tool(
        "phasebench_run_single",
        {
            "spec_path": str(spec_path),
            "profile": "web_preview",
            "storage_backend": "hdf5",
        },
        runner,
    )
    assert res["data_path"].endswith("data.h5")

    inspected = dispatch_tool("phasebench_inspect_ledger", {}, runner)
    assert inspected["matched_count"] == 1
    assert inspected["runs"][0]["storage_backend"] == "hdf5"


def test_all_viz_recipes_use_load_run_data_not_np_load() -> None:
    viz_root = Path(__file__).resolve().parents[2] / "src" / "phasebench" / "viz"
    offenders: list[str] = []
    for py_file in sorted(viz_root.glob("*.py")):
        if "np.load(" in py_file.read_text(encoding="utf-8"):
            offenders.append(py_file.name)
    assert offenders == [], f"Direct np.load() calls remain in viz/: {offenders}"


def test_figure_recipe_and_cli_plot_render_directly_from_hdf5(
    h5py_env: Any,
    tmp_path: Path,
) -> None:
    from phasebench.viz.recipes import get_recipe, resolve_style

    spec_path = _write_minimal_spec(tmp_path / "plot_h5.yaml")
    runs_dir = tmp_path / "runs"

    h5_runner = DefaultExperimentRunner(runs_dir=runs_dir, storage_backend="hdf5")
    artifact = h5_runner.run_single(spec_path, profile="web_preview")
    assert artifact.data_h5_path.suffix == ".h5"

    recipe = get_recipe("tunneling_1d_multipanel")
    fig_art = recipe.render(
        [artifact],
        style=resolve_style("aps_prl_single"),
        out_dir=tmp_path / "figs_api",
    )
    assert fig_art.pdf_path.is_file()
    assert fig_art.svg_path.is_file()
    assert fig_art.preview_png.is_file()

    run_dir = artifact.data_h5_path.parent
    rc = cli.main(
        [
            "plot",
            str(run_dir),
            "--recipe",
            "tunneling_1d_multipanel",
            "--style",
            "aps_prl_single",
            "--out-dir",
            str(tmp_path / "figs_cli"),
        ]
    )
    assert rc == 0
    assert any((tmp_path / "figs_cli").glob("*.pdf"))


def test_figure_recipe_renders_mixed_npz_and_hdf5_runs(
    h5py_env: Any,
    tmp_path: Path,
) -> None:
    from phasebench.viz.recipes import get_recipe, resolve_style

    spec_path = _write_minimal_spec(tmp_path / "mixed_plot.yaml")
    runs_dir = tmp_path / "runs"

    art_npz = DefaultExperimentRunner(
        runs_dir=runs_dir, storage_backend="npz"
    ).run_single(spec_path, profile="web_preview")
    art_h5 = DefaultExperimentRunner(
        runs_dir=runs_dir, storage_backend="hdf5"
    ).run_single(spec_path, profile="web_preview")
    assert art_npz.data_h5_path.suffix == ".npz"
    assert art_h5.data_h5_path.suffix == ".h5"

    recipe = get_recipe("tunneling_1d_multipanel")
    fig_art = recipe.render(
        [art_npz, art_h5],
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs_mixed",
    )
    assert fig_art.pdf_path.is_file()
    assert fig_art.svg_path.is_file()
