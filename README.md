# About
This repository provides code to reproduce the results in the paper [Permutation-preserving Functions and Neural Vecchia Covariance Kernels](URL).

# Layout

```
pkg/                     the NeuVec package: the proposed method, the classic Vecchia GP and the benchmarks
neuvec_exp/              experiment code (importable; every script is run with `python -m`)
  config.py              simulation kernels, dataset presets (Argo, GHRSST), training defaults
  data.py                Vecchia-style loaders: simulated GP draws / datasets stored in data/
  models.py              registry of the methods and their network sizes
  metrics.py             NLL, CRPS, MSE, 95% coverage and their standard errors
  train.py               training loop (Vecchia likelihood) and held-out evaluation
  io.py                  saving and reading result records
  run.py                 CLI: train + evaluate one method on one scenario
  true_kernel.py         CLI: reference scores with the data-generating kernel ("True")
  collect.py             CLI: gather result records into one JSON-Lines file
  prepare/               CLIs: build the Argo, GHRSST and SimLarge_* datasets
  analysis/              CLIs: result tables, seed-sensitivity tables, timing table, SST heatmaps
sweeps/                  shell scripts running the studies (local.sh: laptop, cluster.sbatch: slurm)
R/process_sim_rslt.R     figures and tables of the paper (from results/results.txt)
data/                    datasets (git-ignored; created by neuvec_exp.prepare.*)
results/
  runs/                  one JSON file per run (written by neuvec_exp.run)
  logs/                  stdout of each run in a sweep (git-ignored)
  results.txt            consolidated records (JSON Lines) used by the R script
  timing.txt             training-time logs used by analysis.timing
  seed_sensitivity.*     records and summary of the seed-sensitivity experiment
  plots/                 figures
```

Method names used on the command line and in result files, with their labels in the paper:

| CLI / results            | Paper     | Description |
| :--                      | :--       | :-- |
| `NeuVec`                | NeuVec    | proposed Neural Vecchia kernel |
| `NeuVec_Anchor`         | NeuVec-AK | NeuVec anchored on a Matérn kernel: β = β⁰ + 𝒲^μ, σ = σ⁰·exp(𝒲^σ), networks start at 0 (use `--warmup-iters K` to train the kernel alone first) |
| `NeuVec_BL_Coef`        | NeuVec-AB | NeuVec with a vanilla-MLP coefficient network (ablation) |
| `VGP`                    | MT15      | Vecchia GP with a Matérn-1.5 kernel |
| `VGP_SM`                 | SM        | Vecchia GP with a spectral-mixture kernel |
| `VGP_Wilson2015Deep`     | DTSM      | Vecchia GP with a deep (MLP + SM) kernel |
| `SPGP`                   | SPGP      | sparse pseudo-input GP (`m` pseudo-inputs) |

Older result files (e.g. `results/results.txt`) use the previous names `DeepKernelNNGP` and `DeepKernelNNGP_BL_Coef`; they are mapped to the new names when read.

# Setup
Any recent stable Python / R version should work.
```
python3 -m venv .venv
source .venv/bin/activate
pip install -e pkg
pip install pandas scikit-learn scipy argopy xarray requests netCDF4 matplotlib
```
All commands below are run from this folder.

# Running experiments

## Inputs
One run is configured entirely by named flags (see `python -m neuvec_exp.run --help`):
```
# simulation study: GP draws from a known kernel
python -m neuvec_exp.run --method NeuVec --kernel MyMaternKernel --d 3 --m 30

# stored dataset under data/<name>/seed_<k>/{train,test}/{x,y}.csv
python -m neuvec_exp.run --method VGP --dataset Argo --m 30
```
* `--kernel` is one of `MyMaternKernel`, `MyNSKernel_Lengthscale`, `PeriodicKernel`, `TransformedMaternKernel` (defined in `neuvec_exp/config.py`).
* `--dataset` uses every `seed_<k>` replicate found unless `--n-replicates` is given; the input dimension is read from the data. Dataset-specific options (e.g. Argo's cross-float neighbour search and its NN mean / network size) are presets in `config.py`.
* Training defaults reproduce the paper: 60001 iterations with batch 2048 on GPU, 3001 with batch 1024 on CPU; learning rate 1e-3 with cosine decay; dropout 0.3 for data and 0 for simulation. Each can be overridden (`--n-iter`, `--batch-size`, `--lr`, `--dropout`, ...).

## Outputs
Each run writes `results/runs/<name>.json`, e.g. `sim_MyMaternKernel_NeuVec_d3_m30_seed123.json`:
```
{"data_type": "simulation", "kernel_sim": "MyMaternKernel", "model": "NeuVec",
 "d": 3, "m": 30, "seed": 123,
 "NLL": ..., "NLL_SE": ..., "CRPS": ..., "CRPS_SE": ..., "MSE": ..., "MSE_SE": ...,
 "Coverage95": ..., "Coverage95_SE": ..., "model_specs": {...}, "time_total": ...,
 "run": {"config": {...}, "train_log": [...], "git_commit": ..., "command": ..., ...}}
```
The same record (without `run`) is also printed between `>>>` and `<<<` lines. A run refuses to overwrite an existing file unless `--overwrite` is given (use `--tag` to keep several). Standard errors are over test points in simulation and across replicates for datasets.

Every analysis script accepts a runs folder, a JSON-Lines file, or raw logs with `>>>`/`<<<` blocks. To consolidate runs into a single JSON-Lines file (the format of `results/results.txt`):
```
python -m neuvec_exp.collect results/runs -o results/results.txt
```

# Reproducing the paper

## Datasets
The experiments read datasets from `data/` (git-ignored). Create them with
```
./sweeps/prepare_data.sh                 # Argo, GHRSST and SimLarge_*; or a subset: argo | ghrsst | simlarge
```
Argo and GHRSST are downloaded (internet needed): on the cluster run this on a login node or copy `data/` from your laptop; the slurm jobs only read it. SimLarge is generated locally (4 kernels x 10 replicates, 4000 train / 1000 test).

## Simulation study
```
METHODS="VGP VGP_SM VGP_Wilson2015Deep NeuVec SPGP" KERNELS="MyMaternKernel MyNSKernel_Lengthscale PeriodicKernel TransformedMaternKernel" \
    M_VALUES="10 30 50 70 90" ./sweeps/local.sh sim     # or sbatch on the cluster, see below
```
`local.sh sim` also computes the true-kernel reference (`neuvec_exp.true_kernel`) for each `m` and seed. Grid and seed are environment variables (`SEEDS`, `METHODS`, `KERNELS`, `M_VALUES`, `D`); extra arguments are passed to `neuvec_exp.run`.

## Argo, GHRSST and large simulated datasets
```
DATASETS=Argo   METHODS="VGP VGP_SM VGP_Wilson2015Deep NeuVec SPGP" ./sweeps/local.sh data
DATASETS=GHRSST METHODS="VGP VGP_SM VGP_Wilson2015Deep NeuVec SPGP" ./sweeps/local.sh data
DATASETS="SimLarge_MyMaternKernel SimLarge_PeriodicKernel" METHODS="NeuVec NeuVec_BL_Coef" ./sweeps/local.sh data
python -m neuvec_exp.analysis.visualize_sst  # optional GHRSST heatmaps
```
`DATASETS` takes any folder name under `data/` (Argo: 17 yearly replicates, GHRSST: 20). On the cluster use `EXPERIMENT=data DATASETS="..." sbatch sweeps/cluster.sbatch`.

## Additional experiments (revision)
Two scripts run the experiments needed for the revision (the Argo rerun, GHRSST, seed variability and the paired-test-point protocol). Both loop over methods, kernels/datasets and seeds, call `neuvec_exp.run` (and, for simulations, `neuvec_exp.true_kernel`), and skip runs whose result file already exists, so interrupted sweeps can be restarted.
```
# laptop, small scale (defaults: NeuVec and VGP, one kernel, one seed); settings via environment variables
./sweeps/local.sh sim --n-iter 501
METHODS="NeuVec SPGP" DATASETS="Argo GHRSST" ./sweeps/local.sh data

# Sabine cluster (slurm array job; seed = array task id + 123); run from this folder
sbatch sweeps/cluster.sbatch                                         # sim, m=30, 10 seeds, 4 kernels x 5 methods
EXPERIMENT=data DATASETS="Argo" sbatch --array=0-4 sweeps/cluster.sbatch
EXPERIMENT=data DATASETS="GHRSST" sbatch --array=0-4 sweeps/cluster.sbatch
M_VALUES="10 30 50 70 90" sbatch --array=0-2 sweeps/cluster.sbatch   # error bars of the m-sweep

python -m neuvec_exp.analysis.seed_sensitivity results/runs -o results/seed_sensitivity.md
python -m neuvec_exp.analysis.protocol_check results/runs
```
The options and environment variables are listed at the top of each script. In the simulation, the test points of a run are drawn with `--test-seed` (default: `--seed`), independently of training, so all methods and `neuvec_exp.true_kernel` are scored on identical points (compare runs made on the same device type). `protocol_check` lists runs stopped by the time limit (`RUN_ARGS="--max-hours 20"` raises it) and any scenario whose runs do not share a test seed; older records without a test seed should be rerun.

## Figures and tables
```
python -m neuvec_exp.collect results/runs -o results/results.txt
Rscript R/process_sim_rslt.R                     # figures in results/plots, LaTeX tables
python -m neuvec_exp.analysis.tables results/runs --m 30          # mean ± SE tables (--format markdown)
python -m neuvec_exp.analysis.seed_sensitivity results/seed_sensitivity.txt -o results/seed_sensitivity.md
python -m neuvec_exp.analysis.timing results/timing.txt           # or a runs folder
```


### Anchored NeuVec (pilot)

`NeuVec_Anchor` adds the networks as corrections to a Matérn Vecchia GP. Check the setup with
`python -m neuvec_exp.analysis.anchor_check` (at initialization it must reproduce `VGP`), then e.g.

```bash
METHODS="VGP NeuVec NeuVec_Anchor" ./sweeps/local.sh data --warmup-iters 500
```

`--warmup-iters K` (ignored by the other methods) trains the kernel and mean alone for the first K iterations.

### Network size

`--net-size` picks a preset (`small`, `big`, or the dataset-specific `Argo` / `GHRSST`). Two optional arguments override its two widths:
`--middle-dim` (hidden width) and `--latent-dim` (dimension of the pooled representation). Each takes an integer or `auto`; the default is to keep the preset.
`auto` gives `min(256, 2^ceil(log2(2m)))` for either width (32, 64, 128, 256, 256 for m = 10, 30, 50, 70, 90).
The file name does not encode the size, so add `--tag` when comparing sizes, e.g.

```bash
python -m neuvec_exp.run --method NeuVec --kernel MyMaternKernel --d 3 --m 90 --latent-dim 256 --tag latent256
```
