# Multimode Spin–Boson / Rabi Model Simulation

Exact diagonalization and unitary time-evolution code for a single spin-1/2 coupled to three bosonic (vibrational) modes in an ion-trap / multimode Rabi setting, built with [QuSpin](https://quspin.github.io/QuSpin/).

The codebase supports:
- Exact diagonalization of 3-mode (and 2-mode) spin–phonon Hamiltonians
- Spectral and eigenvector chaos diagnostics (eigenvalue density via KDE, Porter–Thomas distributions)
- Overlap amplitudes $g_\alpha(t)$ and local density of states $\Lambda(\mu, \alpha)$ against uncoupled reference Hamiltonians
- Basis-state time evolution of spin observables, phonon occupations, and two-point correlation functions — parallelizable across HPC cluster nodes via chunking
- Post-processing for thermalization dynamics, Bloch-vector trace distances, Bures path lengths, and **quantum Mpemba effect** crossing times

---

## Physics Model

`hamiltonians.py` implements the ion-trap spin–phonon Hamiltonian in the Lamb–Dicke regime (`one_spin_three_modes`, plus a 2-mode counterpart `one_spin_two_modes`). It uses `spin_basis_1d(L=1, pauli=False)` (where $S^\alpha = \sigma^\alpha / 2$) tensored with `boson_basis_1d(L=3, sps=nc + 1)`, giving Hilbert space dimension $N = 2(n_c + 1)^3$:

- **Mode frequencies:** $\omega_k = \omega_1 \sqrt{\mu_k}$ with $\mu = [1,\; 3,\; 29/5]$
- **Mode participation at the spin ion:** $b_{1k} = [1/\sqrt{3},\; -1/\sqrt{2},\; 1/\sqrt{6}]$
- **Spin–boson couplings** (in units where $\omega_z = 1$):
  $$g_{1,\text{scaled}} = g_1 \sqrt{\omega_1 \omega_z}, \qquad g_k = g_{1,\text{scaled}} \frac{\sqrt{3}\, b_{1k}}{\sqrt{\mu_k}} \quad (k = 2, 3)$$
- **Hamiltonian:**
  $$H = \omega_z S^z + \omega_x S^x + \omega_y S^y + \sum_{k=1}^{3} \omega_k a_k^\dagger a_k + \sum_{k=1}^{3} g_k (S^+ + S^-)(a_k + a_k^\dagger)$$

During Stage 1, `main.py` also diagonalizes two uncoupled reference Hamiltonians ($g_1 = 0$):
- `H0`: $g_1 = 0$ with the same $\omega_x, \omega_y, \omega_z = 1$
- `H0peter`: $g_1 = 0$, $\omega_y = 0$, $\omega_z = 0$ (`no_z_field=True`)

---

## Repository Structure

```text
.
├── hamiltonians.py              # QuSpin Hamiltonian builders (3-mode & 2-mode Lamb–Dicke spin–phonon model)
├── evolution.py                 # Time evolution routines (single state, full/chunked basis states, chunk merging)
├── initial_states.py            # Thermal bosonic + Bloch-vector spin density matrix helpers
├── spectral_density.py          # Gaussian KDE eigenvalue density calculation & plot
├── porter_thomas.py             # Eigenvector intensity histograms vs. GOE/GUE Porter–Thomas distributions
│
├── main.py                      # Main simulation driver (full run or 3-stage --diag-only / --chunk / --merge)
├── main_other_states.py         # Evolves selected eigenstates of the reference Hamiltonian H0peter
│
├── job.json                     # Active parameter sweep configuration read by main.py and main_other_states.py
├── test_job.json                # Small parameter set (nc=2) for quick local testing
├── job_file_syntax.txt          # Quick reference notes on job.json fields and units
├── requirements.txt             # Python package dependencies
│
├── run_cluster.sh               # Master SGE pipeline script: Stage 1 (diag) -> Stage 2 (chunks) -> Stage 3 (merge)
├── submit_diag.sh               # SGE job script for Stage 1 (--diag-only)
├── submit_chunk.sh              # SGE job script for a single Stage 2 chunk (--chunk ID TOTAL)
├── submit_all_chunks.sh         # Helper to submit all Stage 2 chunk jobs independently
├── submit_merge.sh              # SGE job script for Stage 3 (--merge TOTAL)
├── submit_sge.sh                # Single-job SGE script running full main.py without chunking
├── run_cluster_other_states.sh  # SGE job script for main_other_states.py
│
├── get_trace_distances.py       # Reconstructs thermal-state Bloch dynamics, trace distances D(t), fidelity, Bures length l(t)
├── get_mpemba_times D(t).py     # Computes pairwise Mpemba crossing times for trace distance D(t) and exports CSV/plots
├── get_mpemba_times_R(t).py     # Computes pairwise Mpemba crossing times for remaining Bures length R(t)
├── plot_mpemba_times.py         # Generates individual pairwise D(t) crossing plots
│
├── g_alpha.ipynb                # Analysis of overlap amplitudes g_alpha(t) and LDOS Lambda(mu, alpha) for H0
├── g_alpha_H0peter.ipynb        # Analysis of g_alpha(t) and LDOS for H0peter
├── mpemba_time.ipynb            # Comparison of numerical Mpemba crossing times vs. theoretical timescales
└── plots/
    └── mpemba_plots.ipynb       # Publication figures for Bloch trajectories, D(t), fidelity, and Mpemba crossings
```

---

## File-by-File Guide & Manual Parameters

### Core Simulation Modules

#### `hamiltonians.py`
Builds the sparse QuSpin `hamiltonian` objects and tensor-product Hilbert space bases (`spin_basis_1d` $\otimes$ `boson_basis_1d`) for `one_spin_three_modes(config, no_z_field=False)` and its 2-mode counterpart `one_spin_two_modes(config)`. Each function returns a dictionary containing `H`, `basis`, `spin_basis`, `boson_basis`, Hilbert space dimension `N`, and `data_type`. **Manual parameters:** Normal-mode eigenvalues (`muk`), participation amplitudes (`b1k`), the spin energy scale (`omegaz = 1` in `one_spin_three_modes`), and numerical precision (`data_type = np.complex64` in `one_spin_three_modes`) are hardcoded inside the functions; all sweep parameters (`omega1`, `omegax`, `omegay`, `g1`, `nc`) are passed in via `config` from `job.json`, so no manual edits are needed for standard runs unless you want to change precision (e.g., to `np.complex128`) or modify the mode spectrum.

#### `evolution.py`
Implements all unitary time-evolution routines and chunk aggregation: `evolve_single_state` (evolves an arbitrary pure initial state `psi_0` using `H.evolve` and saves spin and phonon observables to `<state_name>.npz`), `evolve_all_basis_states_3_modes` (vectorized eigenbasis evolution over all $N$ rotated spin $\otimes$ Fock basis states, or a contiguous slice `[start_idx, end_idx)` for chunked HPC runs, computing $\langle S^z\rangle$, $\langle\sigma^x\rangle$, $\langle\sigma^y\rangle$, mode phonon numbers $n_{1,2,3}$, and two-point correlators $C_1, C_2$), `merge_evolution_chunks` (validates and concatenates `chunk_*.npz` files into `evolution.npz`), plus legacy 2-mode and density-matrix helpers (`evolve_all_basis_states_2_modes`, `observable_evolution_2_modes`, `observable_evolution_3_modes`). **Manual parameters:** The simulation time grids are hardcoded inside each function rather than in `job.json` — specifically `tS = 1.0 / coupling`, `tmax = 1.2 * tS`, `Ntimes = 100`, `tmaxc = 0.2 * tmax`, `Nt = 8`, `taumax = tmax`, and `Ntau = 100` in `evolve_all_basis_states_3_modes` (and similarly in `evolve_single_state`). Edit those variables directly in `evolution.py` if you need longer evolution windows or finer time resolution.

#### `initial_states.py`
Provides standalone helper functions `thermal_2_modes(config_dict, model_dict)` and `thermal_3_modes(config_dict, model_dict)` that construct full initial density matrices $\rho(0) = \rho_{\text{spin}}(r_0, \theta, \phi) \otimes \rho_{\text{boson}}(\bar{n})$ for thermal phonon states and an arbitrary spin Bloch vector, respecting QuSpin's reversed Fock-state ordering. These helpers are useful when calling `observable_evolution_2_modes` or `observable_evolution_3_modes` directly (the main 3-mode pipeline reconstructs thermal states in post-processing via `get_trace_distances.py`). **Manual parameters:** None — all state parameters (`nc`, `n_bar`, `r0`, `theta`, `phi`, `data_type`) are passed through `config_dict` and `model_dict`.

#### `spectral_density.py`
Contains `calculate_eigenvalue_density(E, folder)`, which estimates the density of states $\rho(E)$ of the exact energy spectrum using SciPy's Gaussian kernel density estimator (`gaussian_kde` with Scott's bandwidth rule), saves the evaluated density and bandwidth factor to `kde.npz`, and exports an overlaid histogram/KDE plot to `eigenvalue_density.jpg`. **Manual parameters:** None required for standard runs; the KDE bandwidth method (`bw_method='scott'`), histogram bin count (`int(np.sqrt(len(E)))`), and plot DPI (`500`) are set directly in the function if you wish to tune the figure.

#### `porter_thomas.py`
Contains `porter_thomas_all_eigenvectors(T, N, folder, eigenvector="all")`, which computes the rescaled eigenvector component intensities $\eta = N |T_{i\mu}|^2$ (across the entire eigenbasis or for a single eigenstate index), histograms them, and overlays the analytical GOE (Orthogonal) and GUE (Unitary) Porter–Thomas curves, saving `porter_thomas_eigenvector_<eigenvector>.pdf`. **Manual parameters:** None required for standard runs; the clipping cutoff (`eta < 10`), maximum bin count (`500`), and plot axis limits (`xmax = 5`, `ylim = (0, 3)`) are set inside the function, and an optional Kolmogorov–Smirnov test block is commented out at the bottom.

---

### Main Drivers

#### `main.py`
The primary simulation entry point. It reads parameter lists from `job.json`, loops over their Cartesian product, creates the parameter-encoded output directory tree, saves `job_config.json`, and orchestrates either a complete single-process run or any of the three chunked stages (`--diag-only`, `--chunk <ID> <TOTAL>`, `--merge <TOTAL>`, with optional `--no-clean`). It also auto-detects SGE task arrays (`SGE_TASK_ID` / `SGE_TASK_LAST`), configures `OMP_NUM_THREADS` from `NSLOTS`, skips already-computed `.npz` files so partial runs can resume safely, and triggers garbage collection / `malloc_trim` between parameter combinations. **Manual parameters:** Physical parameters come from `job.json` and execution mode comes from CLI flags. Inside `loop_function`, the $g_\alpha(t)$ time grid (`t_galpha = np.linspace(0, 0.5, 100)`), the specific eigenvector slices plotted for Porter–Thomas (`all`, `N // 2`, `N // 4`, `(3 * N) // 4`), and the `job.json` filename are hardcoded in the script if you ever need to adjust them.

#### `main_other_states.py`
A secondary runner that reads `job.json`, loads the already-computed Stage 1 eigenbasis files (`E.npz`, `T.npz`, `E0.npz`, `T0.npz`, `T0peter.npz`) for each parameter set, and evolves individual eigenstates `T0peter[:, alpha]` of the reference Hamiltonian `H0peter` using `evolve_single_state`, saving each trajectory to `evolution/eigenstate_<alpha>_H0_peter.npz`. **Manual parameters:** The list of eigenstate indices `alpha` to evolve is hardcoded in `loop_function` (currently `[N//10, 2*N//10, 3*N//10, 4*N//10, 5*N//10, 6*N//10, 7*N//10, 8*N//10]`, with a commented `#for alpha in range(N):` alternative). Edit that loop if you want to evolve all eigenstates, different indices, or eigenstates of `T0` instead of `T0peter`.

---

### Configuration & Dependencies

#### `job.json`
The active JSON parameter file read by `main.py` and `main_other_states.py`. Every entry must be a JSON list (`nc`, `omega1`, `omegax`, `omegay`, `g1`, `theta`, `phi`), and the scripts run every combination in their Cartesian product. **Manual parameters:** Edit this file before every simulation run to choose your cutoff, couplings, frequencies, and Bloch rotation angles.

#### `test_job.json`
A lightweight sample configuration (`nc = 2`, $N = 54$) intended for fast local verification of the codebase. **Manual parameters:** Copy its contents to `job.json` (after backing up `job.json`) when running a quick smoke test.

#### `job_file_syntax.txt`
A plain-text cheat sheet summarizing the `job.json` schema, units ($\omega_z = 1$, $g_1$ in units of $\sqrt{\omega_z \omega_1}$), and meaning of each field. **Manual parameters:** Documentation only (not read by any script).

#### `requirements.txt`
Lists the Python packages required to run all simulations, post-processing scripts, and notebooks (`numpy`, `scipy`, `matplotlib`, `pandas`, `quspin`, `jupyter`, `openpyxl`). **Manual parameters:** None; install with `pip install -r requirements.txt`.

---

### HPC / SGE Cluster Scripts

#### `run_cluster.sh`
Master Sun Grid Engine (SGE) pipeline script that chains all three simulation stages automatically without requiring SGE array jobs: it submits `submit_diag.sh`, submits `TOTAL_CHUNKS` parallel `submit_chunk.sh` jobs held until Stage 1 finishes (`-hold_jid`), and submits `submit_merge.sh` held until all chunk jobs finish. **Manual parameters:** Pass `TOTAL_CHUNKS` on the command line (`./run_cluster.sh 12`, defaulting to `12`). No edits inside the script are needed unless your SGE `qsub` output format differs from `Your job <ID> ...`.

#### `submit_diag.sh`
SGE batch script for Stage 1 (`main.py --diag-only`). It binds `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` to `$NSLOTS` and writes logs to `logs/`. **Manual parameters:** `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` is hardcoded for PHYSON and **must be changed by hand** to your own Python 3.10+ / virtualenv executable when running on another machine or cluster. Also adjust the SGE resource directives at the top (`#$ -pe threads 12`, `#$ -l h_rt=24:00:00`) if your cluster uses different parallel environments or wall-time limits.

#### `submit_chunk.sh`
SGE batch script for a single Stage 2 evolution chunk (`main.py --chunk <CHUNK_ID> <TOTAL_CHUNKS>`). It accepts `CHUNK_ID` and `TOTAL_CHUNKS` as positional arguments or via `qsub -v` and configures multi-threaded OpenMP/BLAS automatically. **Manual parameters:** `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` is hardcoded for PHYSON and **must be changed by hand** to your own Python / virtualenv executable when running elsewhere. Also adjust SGE directives (`#$ -pe threads 12`, `#$ -l h_rt=24:00:00`) as needed.

#### `submit_all_chunks.sh`
Convenience wrapper that submits all Stage 2 chunks `1..TOTAL_CHUNKS` independently to the SGE queue (useful if Stage 1 has already finished and you want to launch Stage 2 manually). **Manual parameters:** Pass `TOTAL_CHUNKS` as a CLI argument (`./submit_all_chunks.sh 12`, default `12`).

#### `submit_merge.sh`
Lightweight single-thread SGE batch script for Stage 3 (`main.py --merge <TOTAL_CHUNKS>`), merging all chunk files into `evolution/evolution.npz` and removing temporary chunks. **Manual parameters:** `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` is hardcoded for PHYSON and **must be changed by hand** when running elsewhere. Pass `TOTAL_CHUNKS` as a CLI argument (default `12`), adjust `#$ -l h_rt=01:00:00` if needed, or add `--no-clean` to the `main.py` call to keep temporary chunk files.

#### `submit_sge.sh`
Single-job SGE script that runs `main.py` end-to-end on one node without chunking, best suited for small-to-moderate cutoffs. **Manual parameters:** `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` is hardcoded for PHYSON and **must be changed by hand** when running elsewhere. Also adjust SGE directives (`#$ -pe threads 12`, `#$ -l h_rt=24:00:00`, optional `h_vmem` or email notifications) for your cluster.

#### `run_cluster_other_states.sh`
SGE batch script that runs `main_other_states.py` with OpenMP/BLAS thread settings matched to `$NSLOTS`. **Manual parameters:** `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` is hardcoded for PHYSON and **must be changed by hand** when running elsewhere. Also adjust SGE directives (`#$ -pe threads 12`, `#$ -l h_rt=24:00:00`) as needed.

---

### Post-Processing & Analysis Scripts

#### `get_trace_distances.py`
Reconstructs the reduced spin dynamics for a 2D grid of initial thermal boson + spin Bloch-vector states from the precomputed basis-state trajectories in `evolution/evolution.npz` and eigenbasis `E.npz`/`T.npz`. For every $(\bar{n}, r_0)$ pair, it computes the energy population distribution $p(E)$, its Gaussian-smoothed version `pE_smooth`, characteristic functions $\chi(t)$ and $\chi_{\text{smooth}}(t)$, Bloch vector trajectories $\langle \sigma^{x,y,z}(t)\rangle$ and their late-time diagonal-ensemble averages `*_de`, trace distance $D(t)$, Uhlmann fidelity, Bures path length $l(t)$, and the corresponding analytical typicality predictions (`trace_distance_theory`, `fidelity_theory`, `l_theory`, `R_theory`, `R_theory_simple`), saving them to `<evolution_folder>/n_bar[... ]_r0_<r0>/distances_evolution.npz`. **Manual parameters (edit at top of file):**
- Target simulation parameters: `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi` (currently `0.7, 0.4, 2.0, 5.0, 19, 0, 0`)
- Base results directory: `results_root` (default `"."`; set to e.g. `"physon_results"` if your simulation outputs live in a subfolder)
- Initial state sweep grids: `states_n = np.linspace(3.5, 5, 16)` and `states_r0 = np.linspace(0.5, 1.0, 16)`
- Analysis tuning parameters: `sigma_samples = 20` (Gaussian smoothing width for `pE_smooth`) and `w = 50` (number of final time steps averaged to estimate the diagonal-ensemble limit `*_de`).

#### `get_mpemba_times D(t).py`
Loads all `distances_evolution.npz` files generated by `get_trace_distances.py`, fits an exponential tail to each state's $p(E)$ to extract `k` and `DeltaE_exp`, computes the energy variance `var_E` and $\Delta E$, and finds all linear-interpolated crossing times between trace-distance curves $D_1(t)$ and $D_2(t)$ for every pair of initial states. It writes all pairwise metrics, the theoretical crossing timescale $\tau = \sqrt{\frac{1}{\Delta E_1^2 - \Delta E_2^2}\ln(D_{0,1}/D_{0,2})}$, and crossing times `t_crossing_1, ...` to `evolution/trace_distance_intersections_wide.csv`, and plots `tau` vs. the first crossing time to `evolution/tau_vs_first_crossing.png`. **Manual parameters (edit at top of file):**
- Target simulation parameters and root path: `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `results_root` (must match `get_trace_distances.py`)
- State grids: `states_n` and `states_r0` (must match `get_trace_distances.py`)
- Optional per-pair plotting block (currently commented out in lines 124–148) can be uncommented if you want individual crossing PNGs saved alongside the CSV.

#### `get_mpemba_times_R(t).py`
Analogous to `get_mpemba_times D(t).py`, but analyzes pairwise crossings of the remaining Bures path length $R(t) = l(t) - l(t_{\max})$ instead of the trace distance $D(t)$. It exports all pairwise records to `evolution/R_intersections_wide.csv` and saves a scatter plot of $\tau$ vs. first crossing time to `evolution/tau_vs_first_crossing.png` (note: this filename overlaps with the plot from `get_mpemba_times D(t).py`). **Manual parameters (edit at top of file):**
- Target simulation parameters and root path: `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `results_root`
- State grids: `states_n` and `states_r0` (must match `get_trace_distances.py`).

#### `plot_mpemba_times.py`
Iterates over a subset of initial states from `distances_evolution.npz`, finds all pairs whose trace-distance curves $D(t)$ intersect, and saves an individual PNG figure with vertical intersection markers for each crossing pair into `evolution/intersection_plots/`. **Manual parameters (edit at top of file):**
- Target simulation parameters and root path: `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `results_root`
- Subsampled state grids: `states_n = np.linspace(3.5, 5, 6)` and `states_r0 = np.linspace(0.5, 1.0, 6)` (must be subsets of the grids computed by `get_trace_distances.py`)
- Matplotlib backend (`# matplotlib.use("TkAgg")` / `# plt.show()`) if interactive display is desired.

---

### Jupyter Notebooks

#### `g_alpha.ipynb`
Explores the survival/overlap amplitudes $|g_\alpha(t)|^2$ and local density of states $\Lambda(\mu, \alpha)$ computed against the uncoupled reference Hamiltonian `H0` (`g_alpha/alpha_*.npz`), applies Gaussian smoothing to $\Lambda(\mu, \alpha)$, and compares the numerical $\langle \sigma^z(t)\rangle$ evolution of individual `H0` eigenstates (and Gaussian mixtures of them) against $|g_\alpha(t)|^4$ / detuned typicality predictions. **Manual parameters (edit in top cells):** `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, the hardcoded `folder = f"physon_results/..."` path, `other_states_folder` / `all_eigenstates_folder` paths, `t_galpha`, chosen eigenstate indices `alphas`, and Gaussian smoothing/packet widths (`w`, `sigma`, `alpha0`).

#### `g_alpha_H0peter.ipynb`
Performs the same $|g_\alpha(t)|^2$, $\Lambda(\mu, \alpha)$, and eigenstate evolution comparison as `g_alpha.ipynb`, but using the zero-field reference Hamiltonian `H0peter` (`g_alpha_H0peter/alpha_*.npz` and `eigenstate_<alpha>_H0_peter.npz`), with publication-style LaTeX/PGF figure sizing configured at the top. **Manual parameters (edit in top cells):** `matplotlib.use("pgf")` / `column_width_pt` / `ratio` (comment out `pgf` if LaTeX is not installed), `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `folder = f"physon_results/..."`, `other_states_folder` / `all_eigenstates_folder`, `alphas`, and smoothing parameters (`w`, `sigma`, `alpha0`).

#### `mpemba_time.ipynb`
Loads `trace_distance_intersections_wide.csv` and `R_intersections_wide.csv` produced by the Mpemba crossing scripts and creates scatter plots comparing numerical first crossing times `t_crossing_1` against early-time Gaussian and exponential analytical estimates of the Mpemba time $\tau$. **Manual parameters (edit in cells 1–2):** `matplotlib.use("pgf")` / figure dimensions, `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `folder = f"physon_results/..."`, and plot axis ranges (`x = np.linspace(0, 0.07, 1000)`).

#### `plots/mpemba_plots.ipynb`
The main publication-figure notebook. For a chosen set of representative initial states (default three $(\bar{n}, r_0)$ pairs), it computes and plots Bloch-vector components $\langle \sigma^{x,y,z}(t)\rangle$, trace distances $D(t)$ and $D^2(t)$, Uhlmann fidelity, Bures path length $l(t)$, remaining length $R(t)$, energy distributions $\rho_{0,\mu\mu}$, and multi-panel Mpemba crossing summaries (including loading the crossing CSVs), saving `.pgf` figures into a local `save_folder` and optionally exporting Bloch trajectories to `spin__boson_model_Bloch_vector.xlsx` via `openpyxl`. **Manual parameters (edit in cells 1–7 & 20):** `matplotlib.use("pgf")` / figure widths, `omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`, `folder = f"../physon_results/..."`, `save_folder`, the list of representative initial states `states = [([3.5,3.5,3.5], 0.9), ...]`, the plot time cutoff `t_cutoff = 0.075`, and the Excel output filename `output_file`.

---

## Requirements & Setup

- **Python**: 3.10+ (tested with Python 3.13)
- **Dependencies**: listed in `requirements.txt`:
  - Core simulation: `quspin`, `numpy`, `scipy`, `matplotlib`
  - Post-processing & notebooks: `pandas`, `jupyter`, `openpyxl` (for Excel export in `plots/mpemba_plots.ipynb`)
  - Optional: a local LaTeX installation if using `matplotlib.use("pgf")` in the plotting notebooks

Example setup using a virtual environment:

```bash
python3 -m venv quspin_venv
source quspin_venv/bin/activate
pip install -r requirements.txt
```

*(If installing QuSpin via Conda instead, follow the official [QuSpin installation instructions](https://quspin.github.io/QuSpin/Installation.html).)*

---

## Configuration (`job.json`)

`main.py` and `main_other_states.py` read simulation parameters from `job.json` in the working directory. **Every value must be a JSON list** — the scripts iterate over the Cartesian product of all parameter lists. Couplings are in units where $\omega_z = 1$, except `g1`, which is scaled by $\sqrt{\omega_1 \omega_z}$.

```json
{
    "nc": [10],
    "omega1": [2.0],
    "omegax": [0.7],
    "omegay": [0.4],
    "g1": [3.0],
    "theta": [0],
    "phi": [0]
}
```

### Parameter Reference

| Key | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `nc` | Yes | — | Phonon Fock-space cutoff per mode (`sps = nc + 1`, total dimension $N = 2(n_c + 1)^3$) |
| `omega1` | Yes | — | Fundamental (COM) vibrational mode frequency $\omega_1$ |
| `g1` | Yes | — | Spin–mode-1 coupling in units of $\sqrt{\omega_1 \omega_z}$ |
| `omegax`, `omegay` | Yes | — | Transverse spin field components $\omega_x, \omega_y$ |
| `theta`, `phi` | No | `0.0` | Spin basis rotation angles in **degrees** used for basis-state time evolution |

> **Tip:** To run a quick local smoke test, copy `test_job.json` (`nc = 2`, $N = 54$) to `job.json` (backing up your original `job.json` first).

---

## How to Run

### 1. Local Execution (Single Process)

Run diagonalization, spectral statistics, and full basis-state evolution in one command:

```bash
OMP_NUM_THREADS=4 python3 main.py
```

By default, `main.py` runs:
1. Hamiltonian construction & exact diagonalization (`E.npz`, `T.npz`, reference Hamiltonians `H0`/`H0peter`, and $g_\alpha(t)$ overlaps)
2. Porter–Thomas eigenvector plots and eigenvalue KDE density
3. Time evolution of all $N$ basis states into `evolution/evolution.npz`

### 2. Three-Stage Chunked Execution (Local or Multi-Node)

For large cutoffs (e.g., `nc >= 15`, where $N \ge 8{,}192$), evolving all basis states in a single run can be slow. `main.py` splits the work into three independent stages:

```bash
# Stage 1: Diagonalize H and compute spectral/eigenvector statistics
python3 main.py --diag-only

# Stage 2: Evolve basis-state chunk k of K (1-indexed; run chunks in parallel)
python3 main.py --chunk 1 12
python3 main.py --chunk 2 12
# ...
python3 main.py --chunk 12 12

# Stage 3: Merge all chunk files into evolution/evolution.npz (deletes temporary chunks by default)
python3 main.py --merge 12
```

Pass `--no-clean` alongside `--merge` if you want to keep the individual `evolution/chunks/chunk_*.npz` files.

### 3. HPC Cluster Execution (Sun Grid Engine / PHYSON)

The provided shell scripts target a Sun Grid Engine (SGE) cluster (configured for the PHYSON cluster at Sofia University, using `-pe threads 12` and `-l h_rt=24:00:00`).

#### Automated 3-Stage Pipeline (Recommended)

```bash
chmod +x run_cluster.sh submit_diag.sh submit_chunk.sh submit_all_chunks.sh submit_merge.sh
./run_cluster.sh 12    # argument = TOTAL_CHUNKS (default: 12)
```

This queues:
1. `submit_diag.sh` (`--diag-only`)
2. `TOTAL_CHUNKS` parallel `submit_chunk.sh` jobs held until Stage 1 finishes (`-hold_jid`)
3. `submit_merge.sh` held until all chunk jobs finish

Monitor jobs with `qstat`; logs are written to `logs/`.

#### Manual / Alternative SGE Submission

- **Submit stages manually:**
  ```bash
  qsub submit_diag.sh
  # After Stage 1 completes:
  ./submit_all_chunks.sh 12
  # After all chunks complete:
  qsub submit_merge.sh 12
  ```
- **Single-node non-chunked job (for smaller `nc`):**
  ```bash
  qsub submit_sge.sh
  ```

> **Adapting to another cluster:** All SGE job scripts (`submit_diag.sh`, `submit_chunk.sh`, `submit_merge.sh`, `submit_sge.sh`, `run_cluster_other_states.sh`) hardcode `PYTHON="/work/p01/pivanov/sw/python/3.11.9/bin/python3"` for PHYSON. **You must change this `PYTHON` path by hand** in those scripts to point to your own Python 3.10+ / virtualenv binary (and adjust the `#$ -pe`, `#$ -l h_rt` SGE directives) when running on another machine or cluster.

### 4. Evolving Individual Reference Eigenstates (`main_other_states.py`)

After Stage 1 has generated `E.npz`, `T.npz`, `E0.npz`, `T0.npz`, and `T0peter.npz`, you can evolve selected eigenstates of `H0peter` (`alpha = N//10, 2*N//10, ..., 8*N//10`) individually:

```bash
python3 main_other_states.py
# Or on SGE:
qsub run_cluster_other_states.sh
```

Results are saved under `<output_folder>/evolution/eigenstate_<alpha>_H0_peter.npz`.

---

## Output Directory Structure & Data Files

`main.py` creates a nested directory path encoding the simulation parameters:

```text
omegax_<omegax>_omegay_<omegay>/omega1_<omega1>/g1_<g1>/theta_<theta>_phi_<phi>/nc_<nc>/
```

Inside each parameter directory:

| File / Folder | Contents |
| :--- | :--- |
| `job_config.json` | Exact parameter dictionary for this run |
| `E.npz`, `T.npz` | Eigenvalues `E` (shape `(N,)`) and eigenvector matrix `T` (shape `(N, N)`, columns are eigenstates) |
| `E0.npz`, `T0.npz`, `E0peter.npz`, `T0peter.npz` | Eigenvalues and eigenvectors of reference Hamiltonians `H0` and `H0peter` |
| `c_mu_alpha.npz`, `c_mu_alpha_peter.npz` | Overlap matrices $c_{\mu\alpha} = (T^\dagger T_0)_{\mu\alpha}$ |
| `g_alpha/`, `g_alpha_H0peter/` | Per-state `alpha_<idx>.npz` containing `Lambda` ($|c_{\mu\alpha}|^2$) and `galpha` ($g_\alpha(t)$) |
| `kde.npz`, `eigenvalue_density.jpg` | Gaussian KDE density of states and histogram plot |
| `porter_thomas_eigenvector_*.pdf` | Porter–Thomas intensity distributions (`all`, `N//4`, `N//2`, `3*N//4`) |
| `evolution/evolution.npz` | Time-evolved observables for all $N$ basis states (details below) |

### Keys in `evolution/evolution.npz`

| Key | Shape | Description |
| :--- | :--- | :--- |
| `t`, `tS` | `(100,)`, scalar | Time grid $t \in [0, 1.2\, t_S]$ and timescale $t_S = 1/g_1$ |
| `tc`, `tau` | `(8,)`, `(100,)` | Time grids for two-point correlation functions |
| `A`, `sigmax`, `sigmay` | `(N, 100)` | $\langle S^z(t)\rangle$, $\langle \sigma^x(t)\rangle$, $\langle \sigma^y(t)\rangle$ for each initial basis state |
| `n1`, `n2`, `n3t` | `(N, 100)` | Phonon number expectations $\langle n_k(t)\rangle$ for modes 1, 2, 3 |
| `C1`, `C2` | `(N, 8, 100)` | Two-point correlators $\langle S^z(t_c+\tau) S^z(t_c)\rangle$ and $\langle P_\uparrow(t_c+\tau) P_\downarrow(t_c)\rangle$ |
| `A10`, `A20`, `B10`, `B20`, `A1B10`, `A2B20` | `(N,)` | Initial ($t=0$) expectation values per basis state |
| `*_diag` | `(N,)` | Diagonal expectation values in the energy eigenbasis |

Because `evolution.npz` stores the evolution of every basis state separately, dynamics for arbitrary initial thermal boson states $\rho_{\text{boson}}(\bar{n}) \otimes \rho_{\text{spin}}(r_0, \theta, \phi)$ can be reconstructed via weighted sums in post-processing without re-running the time evolution.

---

## Post-Processing & Quantum Mpemba Analysis

Once `E.npz`, `T.npz`, and `evolution/evolution.npz` are available, run the post-processing pipeline in order:

> **Note:** Set the target parameter variables (`omegax`, `omegay`, `omega1`, `g1`, `nc`, `theta`, `phi`) and `results_root` (default `"."`) at the top of each post-processing script to match your simulation output directory before running.

1. **Compute thermal-state trajectories & distance measures:**
   ```bash
   python3 get_trace_distances.py
   ```
   Iterates over a grid of mean phonon numbers $\bar{n}$ (`states_n`) and initial Bloch vector lengths $r_0$ (`states_r0`), writing `<evolution_folder>/n_bar[... ]_r0_<r0>/distances_evolution.npz` with energy populations `pE`, characteristic function `chi`, Bloch components `sigmax/y/z`, diagonal-ensemble limits `*_de`, trace distance `trace_distance`, Uhlmann `fidelity`, Bures path length `l`, and analytical/typicality theory curves (`*_theory`).

2. **Extract Mpemba crossing times across state pairs:**
   ```bash
   python3 "get_mpemba_times D(t).py"   # Crossings of trace distance D(t)
   python3 "get_mpemba_times_R(t).py"   # Crossings of remaining Bures length R(t) = l(t) - l(t_max)
   ```
   Outputs:
   - `evolution/trace_distance_intersections_wide.csv` / `evolution/R_intersections_wide.csv`
   - `evolution/tau_vs_first_crossing.png`

3. **Plot individual pairwise crossings (optional):**
   ```bash
   python3 plot_mpemba_times.py
   ```
   Saves pairwise crossing figures to `evolution/intersection_plots/`.

4. **Interactive analysis & publication plots:**
   Open the Jupyter notebooks (`plots/mpemba_plots.ipynb`, `mpemba_time.ipynb`, `g_alpha.ipynb`, `g_alpha_H0peter.ipynb`) to inspect energy distributions, $g_\alpha(t)$ decays, and generate publication figures.
