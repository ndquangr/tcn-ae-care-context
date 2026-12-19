# Effect of temporal context on a TCN autoencoder for early wind-turbine fault detection

Code and compact results for the paper

> Quang Nguyen Dinh, Xuan Duc Nguyen, Manh Hung Nguyen (Posts and Telecommunications Institute of Technology, PTIT).
> *Effect of Temporal Context on a TCN Autoencoder for Early Wind Turbine Fault Detection.*

This repository holds the code written for the study (not the whole working history), the configuration files of every
training run it reports, the compact per-event results needed to recompute the statistics, and the script that rebuilds
the tables and figures of the paper. It is released for transparency of the analysis.

## Built on EnergyFaultDetector

The training and scoring code builds on **[EnergyFaultDetector](https://github.com/AEFDI/EnergyFaultDetector)** by Fraunhofer IEE (MIT licence).
This repository contains only a trimmed and modified copy, kept to reproduce the paper. For the complete, maintained package
and its documentation, please go to the original repository. Our changes are listed in `CHANGES.md`.

## What the paper asks

A temporal convolutional autoencoder (TCN-AE) scores anomalies on SCADA windows of wind turbines. Its *receptive field*
(RF, the span of input time steps on which one output depends) and its *window length* L are two different notions of temporal context.
The study asks how each of them affects early fault detection on the CARE to Compare benchmark (CARE score and its
Earliness component, 95 sub-datasets, 3 wind farms, turbine-cluster bootstrap intervals):

1. **Sweep** - nine TCN configurations with L = 72 and RF from 15 to 213 (dilated and non-dilated variants), 10 seeds each.
2. **Grid** - 11 cells of window length L in {36, 72, 144} crossed with RF in {15, 30, 60, 213}, 10 seeds each,
   trained under deterministic TensorFlow settings.
3. **Constant vs adaptive threshold** - the same models re-scored with the benchmark authors' adaptive threshold.
4. **Robustness checks** - width-matched models, per-farm optimizers, a fixed-stride window variant, scaler fitting, and others.

## Layout

| Path | Content |
|---|---|
| `energy_fault_detector/` | Trimmed copy of the [EnergyFaultDetector](https://github.com/AEFDI/EnergyFaultDetector) package (Fraunhofer IEE, MIT) plus the authors' TCN autoencoder; see `CHANGES.md`, `THIRD_PARTY.md` |
| `aefdy.py` | Standalone CARE runner (per-event / per-farm / per-turbine training and scoring) |
| `train/` | Config generators, grid and check runners, optimizer selection, result collectors |
| `configs/sweep/` | 9 sweep configurations x 3 farms (`lr0.001_batch64`, 27 files) and the `lr0.0005_batch32` robustness variants of the RF 45 and RF 60 configurations (12 files); the 27 farm base configs in `farm_configs/` |
| `configs/grid/` | 33 grid configs (11 cells x 3 farms), `W_CONFIGS.json` ledger, `base/` |
| `configs/checks/` | Robustness-check configs (28 cells x 3 farms = 84 files; 18 of the cells are the 54 optimizer-search configs) and the `X_CONFIGS.json` ledger |
| `configs/optimizer_selection/` | TCN optimizer-selection configs: `tcn` (20) and `tcn_rf45` (10) |
| `configs/care_to_compare/` | The three CARE-to-Compare farm configs used for the adaptive-threshold protocol (from EnergyFaultDetector, modified) |
| `analysis/{A,B,C,E4,E5,M,R1,T,V2,X}/` | Analysis scripts, each with the compact tables it writes |
| `results/summary/` | Compact per-event results of the sweep (`E2_rf/`) and reference tables read by the analysis and by `paper/make_floats.py` |
| `paper/make_floats.py` | Rebuilds Tables I-V and Figures 1-4; the generated files are in `paper/tables`, `paper/figures` |
| `spec/` | Analysis specification of the grid; read `spec/README.md` first |
| `data/CARE_MANIFEST.json` | SHA-256 hashes of the dataset files used (the dataset itself is not included) |
| `tests/` | Small pytest suite |

Analysis block letters: `A` sweep statistics, `B` adaptive-threshold re-scoring and paired analysis, `C` grid analysis,
`E4`/`E5` sensitivity of the adaptive threshold, `M` multiplicity adjustment, `R1` power and farm-stratified checks,
`T` intrinsic autocorrelation time scale tau of each sub-dataset and its interaction with RF, `V2` grid-versus-sweep comparison, `X` robustness checks.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # tests, statistics, tables and figures (no TensorFlow)
pip install -r requirements-train.txt      # only for training / scoring; TensorFlow 2.21, Python 3.11
```

The analysis and `paper/make_floats.py` were run with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.16, statsmodels 0.15,
matplotlib 3.11. The training runs used the pinned versions in `requirements-train.txt`.

## Data

The CARE to Compare dataset is **not** redistributed here. Download it from Zenodo,
DOI [10.5281/zenodo.15846963](https://doi.org/10.5281/zenodo.15846963) (licence CC BY-SA 4.0; paper: Gueck et al.,
*Data* 9(12):138, 2024, https://doi.org/10.3390/data9120138), unpack it so that the directory contains
`Wind Farm A`, `Wind Farm B`, `Wind Farm C`, and set

```bash
export CARE_DATA_ROOT=/path/to/CARE_To_Compare
```

`data/CARE_MANIFEST.json` lists the hashes of the files used. Training and `analysis/T/t_tau.py` need the dataset.
The other analysis scripts need only its event metadata, which falls back to `analysis/A/event_metadata.csv`
when `CARE_DATA_ROOT` is unset.

## Training

All commands run from the repository root. `--code-root .` is the directory that holds `aefdy.py` and `energy_fault_detector/`.

**One model set (sweep configuration, one seed, all 95 sub-datasets):**

```bash
python aefdy.py --mode per-event --farms A,B,C \
  --config-dir configs/sweep/tcn_k8_L2_q1-2_rf45 --config-suffix _lr0.001_batch64 \
  --seed 0 --resume no --output-dir runs/sweep/tcn_k8_L2_q1-2_rf45/seed0
```
The sweep seeds are 0, 1, 42, 123, 2024, 7, 13, 77, 2718, 31415. Regenerate the sweep configs with
`python train/gen_configs_e2.py primary` and `python train/gen_configs_e2.py gate3b`.

**Grid (11 cells x 10 seeds = 110 jobs, deterministic):**

```bash
python train/grid_def.py                       # print the plan
python train/gen_configs_w.py                  # regenerate configs/grid
python train/run_w.py --list
python train/run_w.py --dataset-root "$CARE_DATA_ROOT" --code-root . --python python --phase pilot   # seed 0 only
python train/run_w.py --dataset-root "$CARE_DATA_ROOT" --code-root . --python python --phase all
python train/collect_grid.py --runs-root runs  # flat tables grid_events.csv / grid_jobs.csv
```
`run_w.py` uses every visible GPU (`--per-gpu` processes per GPU) and is resumable.

**Robustness checks (`configs/checks`):**

```bash
python train/x_def.py                          # print the plan
python train/gen_configs_x.py                  # regenerate configs/checks
python train/run_x.py --dataset-root "$CARE_DATA_ROOT" --code-root . --python python
python train/x_collect.py --help               # collect run outputs into tables
```
The optimizer search for the two end-point models (RF 15 and RF 213) is driven by `run_x.py` through `train/x3_select.py`
and `train/select_optimizer.py`.

**Optimizer selection of the TCN (`configs/optimizer_selection`)** holds the leave-one-farm-out search configs (`tcn`, `tcn_rf45`);
the selection rule is in `train/select_optimizer.py`.

Deterministic-training note: grid and check runs set `TF_DETERMINISTIC_OPS=1` and `TF_CUDNN_DETERMINISTIC=1`, fix the
thread pools and re-seed per event; the sweep (`configs/sweep`) was trained without these settings on a different GPU
model and is not bit-reproducible. Re-training on other hardware or library versions will give close but not identical
numbers; the statistics in this repository are computed from the stored per-event results of the reported runs.

## Rebuilding the tables and figures

```bash
python paper/make_floats.py                    # writes paper/tables/table{1..5}.tex, paper/figures/fig{1..4}.pdf
python paper/make_floats.py --out /tmp/out     # elsewhere (copy paper/tables/table*_caption.tex there first, or new captions are drafted)
```
No dataset is needed. The script asserts the selection of every row it prints.

| Float | Content | Function in `paper/make_floats.py` | Main input files |
|---|---|---|---|
| Fig. 1 | Design: architecture and context, design space, pipeline | `make_fig1` | `analysis/A/A_repro_config_seed.csv`, `configs/grid/W_CONFIGS.json`, `analysis/C/results_full/C_sec_cells.csv` |
| Fig. 2 | CARE and components versus RF, sweep and grid | `make_fig2` | `analysis/A/A_repro_config_seed.csv`, `analysis/C/results_full/C_sec_cells.csv`, `analysis/V2/V2_A2_{cells,spearman,slopes}.csv` |
| Fig. 3 | Constant versus adaptive threshold | `make_fig3` | `analysis/B/results_full/B_jobs_long.csv`, `analysis/B/analysis/B_farm_scores.csv`, `B_farmC_identity.json` |
| Fig. 4 | Cost versus accuracy | `make_fig4` | `results/summary/E4_timing/timing_isolated.csv`, `results/summary/E5/F1_timing_isolated_new.csv`, `analysis/C/results_full/C_cost_cells_v2.csv` |
| Table I | The nine configurations, cost, parameters, grid time | `make_table1` | `analysis/A/A_repro_config_seed.csv`, timing files above, `C_cost_cells_v2.csv`, `results/summary/fair_tab_configs.tex` |
| Table II | Slopes per doubling of RF and of L | `make_table2` | `analysis/A/A_mixed_results.csv`, `A_mixed_supp_randomslope.csv`, `analysis/V2/V2_A6_models.csv`, `analysis/C/results_full/C_sec_models.csv`, `results/summary/F2_subscore_trend.csv` |
| Table III | Form of the context effect (absolute RF versus RF/L) | `make_table3` | `analysis/C/results_full/C_main_{decision.json,coefficients.csv}`, `results/summary/G1_qdil_turbine_ci_full.csv`, `B4_tost_earliness_qdil.csv`, `R_rebuttal/*.csv` |
| Table IV | Constant versus adaptive threshold | `make_table4` | `analysis/B/analysis/B_models_P1_P2_paired.csv` |
| Table V | Robustness checks | `make_table5` | `analysis/X/analysis/X_results.csv`, `analysis/R1/R1_strat_models.csv`, `analysis/C/results_full/C_sec_hw_compare.csv`, `results/summary/G1_L40S/analysis/g1_contrasts.csv`, `results/summary/E6_scaler_sensitivity/E6_pha3_summary.json` |

Which script writes which input:

| Input | Script | Needs |
|---|---|---|
| `analysis/A/A_repro_config_seed.csv` and companions | `analysis/A/a_reproduce.py` | `results/summary/E2_rf/` (included); about 2 minutes |
| `A_mixed_results.csv`, `A_mixed_supp_*.csv` | `a_mixed.py`, `a_mixed_supp.py` | included results; bootstrap, several minutes each |
| `analysis/C/results_full/C_main_*`, `C_sec_*` | `analysis/C/c_main.py`, `c_secondary.py` | `results_full/grid_events.csv` (raw runs are used when present); bootstrap |
| `C_cost_cells_v2.csv`, `C_cost_jobs_v2.csv` | `analysis/C/c_cost.py` | raw grid runs (`runs/`), not included |
| `grid_events.csv`, `grid_jobs.csv` | `analysis/C/c_reproduce.py` | raw grid runs |
| `analysis/V2/V2_A2_*`, `V2_A6_*` | `analysis/V2/v2_a2.py`, `v2_a6.py` | included results |
| `analysis/B/results_full/B_*_long.csv` | `analysis/B/b_rescore.py`, `b_collect.py` | raw grid scores (per-time-step), not included |
| `analysis/B/analysis/*` | `analysis/B/b_analysis.py` | `B/results_full`, `C/results_full` |
| `analysis/E4`, `analysis/E5` | `e4_gamma.py`, `e4_collect.py`, `e4_analysis.py`, `e5_*` | raw scores for the first two steps; `*_analysis.py` runs on included tables |
| `analysis/R1/R1_strat_models.csv` etc. | `analysis/R1/r1_strat_boot.py`, `r1_power.py`, `r1_strat_mc.py` | included results |
| `analysis/T/T_*` | `analysis/T/t_tau.py` (needs the dataset), `t_model.py` | `T_tau_per_dataset.csv` (included) |
| `analysis/X/analysis/X_results.csv` | `analysis/X/x_analysis.py` | `X/results_full/X_results/tables` (included) |
| `analysis/M/M_multiplicity.csv` | `analysis/M/m_multiplicity.py` | included results; seconds |

Run an analysis script from its own directory, e.g. `cd analysis/A && python a_reproduce.py`; it rewrites its tables in place.
The reference files in `results/summary/` (timing tables, bootstrap summaries of the sweep, the optimizer-selection
record of the RF 213 model, ...) were produced by tools of the private working repository that are not part of this release; they are provided as inputs.

## Tests

```bash
pytest -q
```
Covers the receptive-field formula `RF = 2*R_enc - 1 + ((L - R_enc) mod s)`, `R_enc = 1 + (k - 1) * sum(q)`, against the
nine sweep configurations and the grid ledger; construction of the TCN model (skipped when TensorFlow is not installed);
recomputation of table values from the result CSVs; and regeneration of the five tables.

## Limitations

- The sweep has no raw per-time-step scores in this repository, and the grid's per-time-step scores, model weights, raw
  SCADA data and run logs are not shared; analyses that need them (adaptive-threshold re-scoring, cost tables) can only be rerun after retraining.
- Retraining yields close but not bit-identical numbers (see the deterministic-training note); the sweep was not trained deterministically.
- The grid analysis specification in `spec/` was fixed in a private repository before the full grid results; the dates
  cannot be verified from this repository, and the specification is not in a public registry.
- Results are for one benchmark (CARE to Compare, three farms, 95 sub-datasets) and one architecture family.
- The robustness checks and some post hoc analyses are exploratory; the paper states which inferences are confirmatory.
- Some reference files in `results/summary/` have no generating script here; their provenance is the private working repository.

## Citation

If you use this code, cite the paper above (publication details to be added) and the CARE to Compare dataset and
the upstream [EnergyFaultDetector](https://github.com/AEFDI/EnergyFaultDetector) (see `THIRD_PARTY.md`).

## Licence

MIT, except `analysis/A/event_metadata.csv`, which is derived from the CARE dataset (CC BY-SA 4.0). The authors' MIT notice is in `LICENSE`. Third-party material is listed in `THIRD_PARTY.md`. The upstream MIT notice (Fraunhofer IEE) is in
`energy_fault_detector/LICENSE` and covers the files of that directory and of `configs/care_to_compare/` that originate from upstream; the authors' additions and
modifications there are listed in `CHANGES.md`.
