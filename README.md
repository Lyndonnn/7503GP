# Stage-Decoupled RDDM Prototype for LOLv1

This repository is a course-project experiment codebase built on top of the public official [RDDM repository](https://github.com/nachifur/RDDM).

Important scope note:

- This is **not** an official DRDD reproduction.
- I could not verify a public official DRDD implementation.
- The code here is a **DRDD-inspired, stage-aware inference prototype** built from the public RDDM low-light restoration path.
- All stage-splitting, FISTA denoising, and allocator logic in this repo are course-project extensions, not claims about the original authors' official code.

## What Was Reused From Upstream RDDM

The project reuses the public RDDM LOL experiment structure conceptually, specifically the public low-light experiment:

- `experiments/3_AOSA_test_lol_timestep5_1e-2_reinit_weight`

The minimal reusable path was:

- `UnetRes`
- `ResidualDiffusion`
- the coupled `ddim_sample`-style restoration update
- checkpoint loading through the saved diffusion-model `state_dict`

Those pieces were vendored into [`src/models/rddm_core.py`](src/models/rddm_core.py) as an inference-only core so the rest of this repo can stay modular and self-contained.

## Prototype Design

The public RDDM repo exposes a **single coupled restoration update** at inference time. It does **not** expose a public official two-stage DRDD sampler.

Because of that, this repo implements the closest practical stage-aware approximation:

- `stage_r`: keeps only the residual-oriented drift term from the upstream coupled update.
- `stage_d`: keeps only the denoising-oriented drift term from the upstream coupled update.
- `baseline`: runs the original coupled update over a chosen budget.
- `fista`: keeps `stage_r` unchanged, and replaces `stage_d` with a FISTA-style accelerated denoising update.
- `allocator`: fits a surrogate quality surface from pilot grid results, then chooses `(K_r, K_d)` under `K_r + K_d = B` and runs the FISTA sampler.

That approximation is implemented in:

- [`src/models/stage_sampler.py`](src/models/stage_sampler.py)
- [`src/models/fista_sampler.py`](src/models/fista_sampler.py)
- [`src/models/allocator.py`](src/models/allocator.py)

## Repository Layout

```text
.
├── README.md
├── requirements.txt
├── environment.yml
├── setup.sh
├── configs
│   ├── lolv1_allocator.yaml
│   ├── lolv1_baseline.yaml
│   ├── lolv1_fista.yaml
│   └── lolv1_grid.yaml
├── scripts
│   ├── download_or_link_data.sh
│   ├── prepare_lolv1.py
│   ├── run_baseline.py
│   ├── run_grid.py
│   ├── run_fista.py
│   ├── fit_allocator.py
│   ├── run_allocator.py
│   ├── make_figures.py
│   ├── make_qualitative_panel.py
│   └── eval_metrics.py
├── src
│   ├── data
│   │   └── lol_dataset.py
│   ├── models
│   │   ├── allocator.py
│   │   ├── fista_sampler.py
│   │   ├── rddm_core.py
│   │   ├── rddm_wrapper.py
│   │   └── stage_sampler.py
│   └── utils
│       ├── io.py
│       ├── logging.py
│       ├── metrics.py
│       ├── plotting.py
│       ├── seed.py
│       └── timing.py
├── outputs
│   └── .gitkeep
└── notebooks
    └── quick_debug.ipynb
```

## Environment Setup

### Option 1: pip

```bash
bash setup.sh
```

### Option 2: conda

```bash
conda env create -f environment.yml
conda activate drdd-stage-proto
```

## Expected LOLv1 Directory Layout

This repo expects the LOLv1 test split in one of these layouts:

```text
data/lolv1/eval15/low
data/lolv1/eval15/high
```

or

```text
data/lolv1/low
data/lolv1/high
```

To create a stable paired manifest:

```bash
python3 scripts/prepare_lolv1.py \
  --source-root data/lolv1 \
  --manifest-path data/lolv1/lolv1_test_manifest.csv
```

To link an existing dataset directory into the repo:

```bash
bash scripts/download_or_link_data.sh /path/to/LOL-v1 data/lolv1
```

## Checkpoint Placement

Place the pretrained RDDM low-light checkpoint here by default:

```text
checkpoints/rddm_lolv1/model-80.pt
```

Expected checkpoint formats:

- upstream-style trainer checkpoint containing a top-level `"model"` state dict
- or a raw `ResidualDiffusion.state_dict()`

If your checkpoint lives elsewhere, pass `--checkpoint /path/to/model.pt` on the command line.

## Commands

### 1. Baseline restoration inference on LOLv1

```bash
python3 scripts/run_baseline.py \
  --config configs/lolv1_baseline.yaml \
  --sampling-timesteps 5 \
  --output-dir outputs/results/baseline_t5
```

### 2. Stage-budget grid over `(K_r, K_d)` with `K_r + K_d = B`

```bash
python3 scripts/run_grid.py \
  --config configs/lolv1_grid.yaml \
  --budgets 4 6 8 10 \
  --output-root outputs/results/grid
```

### 3. One FISTA-style run

```bash
python3 scripts/run_fista.py \
  --config configs/lolv1_fista.yaml \
  --budget 8 \
  --k-r 4 \
  --k-d 4 \
  --output-dir outputs/results/fista_B8_Kr4_Kd4
```

### 4. Fit the KKT-style allocator from pilot grid results

```bash
python3 scripts/fit_allocator.py \
  --grid-csv outputs/results/grid/all_results.csv \
  --metric psnr \
  --budgets 4 6 8 10 \
  --output-json outputs/allocator/allocator_psnr.json \
  --output-csv outputs/allocator/allocator_choices.csv
```

### 5. Run allocator-selected splits

```bash
python3 scripts/run_allocator.py \
  --config configs/lolv1_allocator.yaml \
  --allocator-json outputs/allocator/allocator_psnr.json \
  --budgets 4 6 8 10 \
  --output-root outputs/results/allocator
```

### 6. Recompute metrics for an existing image directory

```bash
python3 scripts/eval_metrics.py \
  --pred-dir outputs/results/baseline_t5/images \
  --gt-dir data/lolv1/eval15/high \
  --output-csv outputs/results/baseline_t5/recomputed_metrics.csv
```

### 7. Generate plots

```bash
python3 scripts/make_figures.py \
  --results-csv \
    outputs/results/grid/all_results.csv \
    outputs/results/allocator/all_results.csv \
  --output-dir outputs/figures \
  --heatmap-budget 8
```

### 8. Optional qualitative panel

```bash
python3 scripts/make_qualitative_panel.py \
  --method-dir \
    baseline=outputs/results/baseline_t5/images \
    allocator=outputs/results/allocator/B8/images \
  --output-path outputs/figures/qualitative_panel.png
```

## Output Structure

Each run writes:

- `metrics_per_image.csv`
- `metrics_summary.csv`
- `run_config.json`
- `images/` if image saving is enabled

Grid and allocator scripts also write merged CSVs:

- `all_results.csv`
- `summary_results.csv`

Figures are saved under:

- `outputs/figures/pareto_frontier.png`
- `outputs/figures/heatmap_B8.png`
- `outputs/figures/quality_vs_budget.png`
- `outputs/figures/qualitative_panel.png`

Logs are saved under:

- `outputs/logs/`

## Smoke-Test Mode

Every main inference script supports a smoke-test flag:

```bash
python3 scripts/run_grid.py \
  --config configs/lolv1_grid.yaml \
  --budgets 4 \
  --smoke-test \
  --skip-lpips
```

That limits the run to 1-2 images through the config-controlled smoke-test cap and is useful for Colab/debugging.

## Colab

Use [`notebooks/quick_debug.ipynb`](notebooks/quick_debug.ipynb).

The notebook includes cells to:

- clone or pull the repo
- install dependencies
- optionally mount Google Drive
- point the scripts at your dataset and checkpoint
- run a tiny smoke test
- run a full grid search

## Troubleshooting

### Missing checkpoint

If you see `Checkpoint not found`, place the RDDM checkpoint at:

```text
checkpoints/rddm_lolv1/model-80.pt
```

or pass `--checkpoint`.

### LPIPS fails offline

`lpips` may trigger a one-time download of the torchvision AlexNet weights if they are not already cached.

For smoke tests in offline environments:

```bash
--skip-lpips
```

For full experiments, make sure those weights are cached first or run once with internet access.

### Data pairing errors

Run:

```bash
python3 scripts/prepare_lolv1.py --source-root data/lolv1
```

to verify that the low/high filenames pair correctly.

### Matplotlib cache issues

The plotting utilities force a writable local `MPLCONFIGDIR` under `outputs/.mplconfig`, so figure generation should work in Colab and other restricted environments.

## Reproducibility Notes

- Seeds are applied through `src/utils/seed.py`.
- Runtime is measured per image in milliseconds.
- Metrics are written per image and averaged per run.
- Baseline, grid, FISTA, and allocator entrypoints all resolve paths from YAML configs and CLI overrides.
- This repository documents every non-upstream approximation explicitly; it does **not** claim to reproduce any official DRDD code.
