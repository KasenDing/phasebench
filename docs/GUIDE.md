# PhaseBench User & Maintainer Guide

This guide walks through the repository layout, core concepts, step-by-step commands for running your first experiment, trade-offs between configuration options, and the verification checklist for maintaining the codebase.

## 1. Repository Layout

PhaseBench is an open-source workbench for reproducible computational physics experiments. Every experiment starts from a structured YAML specification file (`experiment.yaml`), runs a deterministic numerical solver, checks physical conservation and convergence thresholds, and renders publication-ready vector figures.

The top-level directories and files serve the following roles:

- `src/phasebench/`: Contains all Python source code for the package.
  - `src/phasebench/core/`: Holds the shared framework modules, including plugin interfaces (`contracts.py`), the plugin lookup table (`registry.py`), the experiment orchestration engine (`runner.py`), the array storage layer (`storage.py`), and the community gallery generator (`gallery.py`).
  - `src/phasebench/domains/`: Holds the numerical solvers and observable calculators, organized into three physics domains: `quantum/` (quantum mechanics), `statphys/` (statistical physics), and `thermo/` (thermodynamics and stochastic dynamics).
  - `src/phasebench/viz/`: Holds publication figure recipes (`FigureRecipe` classes) that convert saved simulation arrays into journal-sized PDF, SVG, and PNG plates.
  - `src/phasebench/cli.py`: Implements the `phasebench` command-line interface (CLI), which is the text-based terminal tool used to list, validate, run, plot, and audit experiments.
- `reproductions/`: Contains 30 ready-to-run reference benchmarks. Each subdirectory includes an `experiment.yaml` specification file and a short description.
- `schemas/experiment.schema.json`: Defines the JSON Schema (a machine-readable structure rulebook) used to check that every `experiment.yaml` file contains valid parameter types, required fields, and properly formatted literature identifiers (`arxiv_doi`).
- `web/`: Contains 15 zero-backend interactive browser probes written in standalone HTML and JavaScript. "Zero-backend" means no local server is required; you can open `web/hub.html` directly in any modern web browser to explore physics models interactively.
- `docs/`: Stores project documentation, including the development roadmap (`docs/ROADMAP.md`), the automated Community Reproduction Gallery (`docs/GALLERY.md`), and this guide (`docs/GUIDE.md`).
- `tests/`: Contains automated unit tests (`tests/unit/`) and analytical benchmark tests (`tests/analytical/`) executed with `pytest` to verify that every change preserves physical accuracy and API compatibility.

## 2. Core Terms Explained

- **Solver**: A Python class that runs a deterministic numerical algorithm for a specific physics model (for example, `statphys.ising_2d_mc` simulates the 2D Ising model using Monte Carlo sampling).
- **Observable**: A Python class that extracts a physical measurement from raw solver output (for example, magnetization, free-energy difference, or transmission probability), often alongside a statistical standard error (`stderr`).
- **Compute Profile (`compute_profiles`)**: A named grid and sampling preset inside `experiment.yaml`. Most specifications provide two profiles: `web_preview` (fast, small-scale settings that finish in a few seconds for learning or debugging) and `paper_grade` (high-resolution settings that take longer but achieve publication-level accuracy).
- **Physics Audit (`audit_thresholds`)**: An automated quality check executed immediately after a solver finishes. It compares measured numerical residuals (such as energy drift, norm error, or thermalization drift) against configured upper bounds and reports `PASS` or `FAIL`.
- **Ledger (`runs/ledger.jsonl`)**: An append-only JSON Lines log file inside the run output directory. Every completed run appends one JSON line containing its unique `run_id`, content hash, storage format, audit result, observables, and `arxiv_doi` reference.
- **Literature Provenance (`arxiv_doi`)**: A canonical paper identifier stored in `experiment.yaml`, formatted either as a Digital Object Identifier (DOI, such as `10.1103/PhysRevLett.78.2690`) or as an arXiv identifier (such as `arXiv:2301.00001`).

## 3. Step-by-Step Walkthrough

Open a terminal window (Terminal on macOS/Linux, or PowerShell/Git Bash on Windows) and run each step from the root directory of your cloned `phasebench` repository.

### Step 1: Install the package and development dependencies

- **Where to run**: In the repository root directory.
- **Command to enter**:
  ```bash
  pip install -e ".[dev]"
  ```
  If you also want to save simulation arrays in native HDF5 (`.h5`) format, include the optional `hdf5` extra:
  ```bash
  pip install -e ".[dev,hdf5]"
  ```
- **Expected result**: Python installs the required scientific libraries (`numpy`, `scipy`, `matplotlib`, `pyyaml`, `jsonschema`, `pytest`) and registers the `phasebench` command in your environment, ending with `Successfully installed phasebench-...`.

### Step 2: Inspect available solvers, observables, recipes, and reproductions

- **Where to run**: In the repository root directory.
- **Command to enter**:
  ```bash
  phasebench list
  ```
- **Expected result**: The terminal prints four grouped lists showing all 30 registered `Solvers`, 66 `Observables`, 30 `Figure Recipes`, and 30 `Reproductions` under `reproductions/`.

### Step 3: Validate an experiment specification before running it

Validating first catches typos or invalid parameter types before spending compute time.

- **Where to run**: In the repository root directory.
- **Command to enter**:
  ```bash
  phasebench validate reproductions/ising_2d_phase_transition/experiment.yaml
  ```
- **Expected result**: The terminal prints a single confirmation line starting with `VALID:`, showing the experiment ID, solver name, and `arxiv_doi`:
  ```text
  VALID: reproductions/ising_2d_phase_transition/experiment.yaml (experiment_id=ising_2d_phase_transition, solver=statphys.ising_2d_mc, arxiv_doi=10.1103/PhysRev.65.117)
  ```

### Step 4: Run a fast preview experiment

- **Where to run**: In the repository root directory.
- **Command to enter**:
  ```bash
  phasebench run reproductions/ising_2d_phase_transition/experiment.yaml --profile web_preview
  ```
- **Expected result**:
  - The terminal prints `[PASS]`, the generated `run_id`, the saved data file path (default `runs/<run_id>/data.npz`), each audit residual, and the measured observables.
  - A new folder `runs/<run_id>/` is created containing `metadata.json` and `data.npz`, and a matching record is appended to `runs/ledger.jsonl`.

### Step 5: Render a publication-grade vector figure

- **Where to run**: In the repository root directory.
- **Command to enter** (replace `<run_id>` with the actual folder name printed in Step 4):
  ```bash
  phasebench plot runs/<run_id>
  ```
- **Expected result**: The terminal prints `[QC PASS]` along with paths to the generated PDF, SVG, and PNG files (saved inside `runs/<run_id>/figures/` by default). When `export_tex_macros: true` is enabled in `experiment.yaml`, a `.tex` macro file is also exported for direct citation in LaTeX manuscripts.

### Step 6: Regenerate the Community Reproduction Gallery

- **Where to run**: In the repository root directory.
- **Command to enter**:
  ```bash
  phasebench gallery --output docs/GALLERY.md
  ```
- **Expected result**: The terminal prints `WROTE: docs/GALLERY.md (30/30 valid, 30/30 with arxiv_doi)` and refreshes `docs/GALLERY.md` with up-to-date provenance and audit badges.

## 4. Choosing Between Configuration Options

### Storage Backend: `--storage npz` vs. `--storage hdf5`

When calling `phasebench run`, you can choose how numerical arrays are written to disk.

| Option | Pros | Cons | Best Suited For |
| :--- | :--- | :--- | :--- |
| **`npz` (default)** | Requires zero extra dependencies beyond NumPy; produces a single compact `data.npz` file that is easy to archive and share. | Reading one array decompresses the archive entry; does not support partial slice loading from disk. | Everyday experiments, quick reproductions, lightweight CI jobs, and sharing self-contained run folders. |
| **`hdf5` (`.h5`)** | Stores hierarchical datasets with gzip compression, supports partial slice reading for large multidimensional grids, and embeds provenance metadata in root attributes. | Requires installing the optional `h5py` package (`pip install 'phasebench[hdf5]'`). | Large-scale `paper_grade` simulations and workflows that inspect outputs with external HDF5 tools (such as HDFView, MATLAB, or ParaView). |

Both backends are completely transparent to `phasebench plot`: all figure recipes load arrays through `phasebench.core.storage.load_run_data`, which detects `.npz` and `.h5` files automatically.

### Execution Mode: Single Run vs. Parameter Sweep (`--sweep`)

| Option | Pros | Cons | Best Suited For |
| :--- | :--- | :--- | :--- |
| **Single run (default)** | Fastest turnaround; evaluates one fixed parameter point from `experiment.yaml` with minimal output. | Produces data for only a single parameter point, so phase curves require multiple manual runs. | Verifying a new specification, debugging solver behavior, or inspecting a single critical point. |
| **Parameter sweep (`--sweep`)** | Automatically evaluates the full Cartesian product defined under `sweep`, runs uncached points in parallel (`--max-workers`), and skips already-completed points found in `ledger.jsonl`. | Total runtime scales linearly with the number of uncached parameter combinations. | Generating phase diagrams, scaling curves, and multi-point paper figures. |

## 5. Maintainer Verification Checklist

Before committing code changes, run the following checks from the repository root:

1. **Run unit tests**:
   ```bash
   PYTHONPATH=src pytest tests/unit/ -v
   ```
   **Expected result**: Every test reports `PASSED` with zero failures.
2. **Run analytical benchmarks** (required whenever modifying a solver or observable):
   ```bash
   PYTHONPATH=src pytest tests/analytical/ -v
   ```
   **Expected result**: All analytical reference comparisons pass within their physical tolerance bounds.
3. **Readability and maintainability check**:
   - Prefer clear, descriptive variable and function names over cryptic abbreviations.
   - Document public functions with concise docstrings stating purpose, arguments, return values, and exceptions.
   - Add brief inline comments above non-obvious branches (for example, HDF5 scalar compression rules or Markdown URL escaping) explaining why the safeguard exists.
