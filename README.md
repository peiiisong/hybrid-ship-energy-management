# Hydrogen-electric ship energy management under load uncertainty

Simulation data and Python code for **Hydrogen-electric ship energy management under load uncertainty: Hierarchical optimization with Beta whitening** by Peipei Song, Shuhua Mao and Hanxue Hu.

This repository reproduces the experiments in Section 5. At each 15-minute decision, a policy selects a quantile level. Uniform or Beta whitening converts the forecast intervals for the remaining voyage into a load profile. The lower layer schedules fuel cell output, battery power and hydrogen refueling. Only the first decision is implemented, with a correction for actual demand. The next decision uses the updated energy state.

The release contains the **900 synthetic voyages**, their generation parameters and seeds, and the code to train and evaluate the models. No fitted models, forecasts, experimental results or manuscript files are included.

## Quick start

**Running `python run.py` starts the full study with two CPU workers.** For a short check, use `python run.py smoke` after installing the dependencies.

### Set up the environment

Use Python 3.12. Run the commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Then install the pinned packages.

```bash
python -m pip install -r requirements.txt
```

The original experiments used Python 3.12.16. The full reproduction used Python 3.12.3. Both runs used PyTorch 2.14.1+cpu and HiGHS 1.14.0 via `highspy`. No GPU is required. Solver timings may vary by machine and system load.

### Check the data and test the pipeline

```bash
python src/voyages.py --rebuild
python run.py smoke
```

The first command verifies the data splits, regenerates all 900 load profiles in memory and checks their fingerprints. It leaves the supplied files unchanged.

The smoke test uses persistence forecasts, global Beta whitening, the fixed policy and one seed each for DDQN and TD3. It uses 10 training episodes per agent and two pretraining updates. Its outputs go to `outputs/smoke/`. Use the full study for comparisons with the paper.

## Reproduce the experiments

```bash
python run.py
```

This is equivalent to `python run.py all --workers 2`. It runs 41 forecast configurations, 315 main policy runs and 160 ablation runs, then performs the quantile sweep, benchmarks the solver and generates numerical summaries. The full study can take more than a day. Use `python run.py all --workers 1` on machines with limited memory. Run only one driver per output directory.

To generate the PDF figures after the full study finishes, run the plotting script separately.

```bash
python src/figures.py
```

### Run in PyCharm

Select the project interpreter and open `run.py`. In **Run > Edit Configurations**, set the script parameters for the desired run.

| Purpose | Script parameters |
| --- | --- |
| Full study with two workers | Leave blank or enter `all --workers 2` |
| Short pipeline check | `smoke` |
| Main experiment only | `main` |

### Run individual stages

Each stage runs its prerequisites as needed. The summary and plotting commands read completed experiments.

| Command | Scope | Manuscript |
| --- | --- | --- |
| `python run.py forecast` | Forecast training, interval calibration, Beta estimation and repeated seeds | Tables 4–6, Figure 4 |
| `python run.py main` | Fixed quantiles, DDQN and TD3, including the forecast bias tests | Tables 7–8, Figures 5, 7, 8 and 10 |
| `python run.py sweep` | GBQR, three whitening methods and 16 quantile levels | Figure 6 |
| `python run.py ablation` | GBQR with both Beta methods, full policies and four ablations | Figure 9 |
| `python run.py timing` | LP-first dispatch vs. direct MILP on matched states | Section 5.5 |
| `python run.py summarize` | Compute numerical tables and series after the required stages | Tables 4–8, Figures 4–10 |
| `python src/figures.py` | Redraw experimental figures from the summary CSVs | Figures 4–10 |

Outputs are generated locally in `outputs/paper/`. Summaries are under `summary/`, plots under `figures/`, and the benchmark in `timing.csv`. Figures reproduce the plotted quantities with a portable layout. All generated files under `outputs/` are ignored by Git. The main driver and optional plotting command both accept `--output PATH` to choose another parent directory.

Rerun the same command to reuse completed jobs in the same environment. If inputs, code or library versions change, select a new output directory. Only reuse files produced by your own runs, as intermediate caches contain Python pickles.

## Study design

- **Voyage.** Two 18-nautical-mile sailing segments of three hours each, separated by one hour at berth. Each voyage contains 28 periods. During periods 13–16 the fuel cell is off, the battery supplies the load and refueling is permitted.
- **Forecasts.** Persistence, LSTM, BiLSTM, GBQR (`qr`) and QR-LSTM (`qrlstm`) produce nominal 90% intervals. The four learned predictors use seeds 20261130–20261139 for evaluation. Dispatch uses seed 20261130 throughout.
- **Whitening.** The codes `uniform`, `beta_global` and `beta_phase` denote uniform, global Beta and condition-specific Beta whitening. The forecast-specific Beta parameters are estimated from the training data at run time.
- **Policies.** The fixed policy selects one quantile level on the validation set. DDQN chooses from 0.20, 0.35, 0.50, 0.75 and 0.95 at each step. TD3 selects a continuous value in [0.20, 0.95]. Training uses seeds 42–51 and two shuffled passes through the 540 training voyages per seed.
- **Costs.** Table 7 sums execution costs across the same 180 test voyages within each run, then reports the mean and sample standard deviation across training seeds. Table 8 gives per-voyage means. Figure 5 compares seed-averaged costs on paired voyages and counts savings exceeding 0.01 CNY. The reserve penalty enters planning only.
- **Sensitivity.** For GBQR with condition-specific Beta whitening, the point forecast and both interval bounds are scaled together before whitening. Actual loads, fitted policies and Beta parameters remain unchanged.

## Source files

| File | Purpose |
| --- | --- |
| [data/README.md](data/README.md) | Data provenance, schema, splits and regeneration |
| [src/voyages.py](src/voyages.py) | Simulation calibration, generation and integrity checks |
| [run.py](run.py) | Command-line entry point and parallel execution |
| [src/engine.py](src/engine.py) | Forecasting, whitening, the dispatch model, first-step correction and reinforcement learning |
| [src/experiments.py](src/experiments.py) | Experiment configurations, policy evaluation and quantile sweeps |
| [src/timeout_retry.py](src/timeout_retry.py) | Per-solve time limits and retries for HiGHS |
| [src/benchmark.py](src/benchmark.py) | Matched-state solver benchmark |
| [src/analysis.py](src/analysis.py) | Forecast metrics, cost comparisons and paired ablation intervals |
| [src/figures.py](src/figures.py) | Optional plots of the simulation experiments |

## Data attribution

The synthetic loads were calibrated using operational data from the research ship *Gunnerus*. The original measurements are available separately from the [Gunnerus Open Data Set](https://github.com/shiplab/gunnerus/tree/main/operational/power-energy-2023). The simulated ship and its hydrogen system are study scenarios. See the [data documentation](data/README.md) for details.
