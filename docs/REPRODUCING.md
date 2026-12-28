# Reproducing the experiments

Install the project as described in the [README](../README.md#installation), then
run these commands from the repository root.

> [!NOTE]
> The scripts write to `reports/` by default and will overwrite the committed
> results. Work on a branch, or pass a different output directory where a
> command accepts one.

## What you need

| Stage | Requirements |
|---|---|
| Rebuild tables and plots | Any platform, no dataset |
| Prepare the dataset | `7z`, an 8 GB download and room for a 15 GB CSV |
| Arm 0 | CPU |
| Arm 1 | Apple GPU, CUDA or CPU; the published runs used an Apple M5 |
| Arms 2 to 4 | Apple Silicon, because they use MLX |

## 1. Prepare the data

```bash
make inspect-full
uv run python scripts/prepare_model_data.py \
    --input data/raw/platform_full.csv --output data/processed/platform_model_ready.jsonl
uv run python scripts/build_splits.py
```

`make inspect-full` extracts only the Platform file from the archive, using HTTP
range requests, then writes `reports/phase1_platform.json`. The last command
writes the split to `reports/results/splits/platform_splits.json`. It should
contain 72,736 training, 15,585 validation, 15,585 in-distribution test and
18,590 temporal-shift test issues.

### Check the small sample first

```bash
make inspect-sample
```

This downloads the 2.9 MB upstream sample, verifies its checksum and writes
`reports/phase1_sample.json`. The sample contains only issues from Eclipse CDT,
so it checks parsing and nothing about Platform.

### If range requests are not available

`make download-full` downloads the whole 17.2 GB archive and verifies it.
Extract the Platform file from it with:

```bash
uv run python scripts/prepare_data.py extract-platform \
    --local-archive data/raw/Eclipse_dataset.zip --output data/raw/platform_full.csv
```

## 2. Run the model arms

```bash
# Arm 0: TF-IDF + logistic regression, all training sizes
uv run python scripts/train_baseline.py

# Arm 1: DistilBERT. Start with one small run, then drop the flags for the full sweep
uv run python scripts/train_encoder.py --regime 50 --seeds 0

# Arms 2 and 3: prompted Qwen2.5-1.5B
uv run python scripts/evaluate_llm.py

# Arm 4: QLoRA training, then evaluation of the saved adapter
uv run python scripts/train_lora.py --regime 50 --seeds 0
uv run python scripts/evaluate_lora.py \
    --adapter-path data/checkpoints/arm4/regime_50_seed0 --regime 50 --seed 0
```

`--regime` accepts `50`, `200`, `1000` or `full`. Repeat both Arm 4 commands for
each training size and seed. The published run used seeds 0, 1 and 2, but only
seed 0 at `full`.

On the original laptop, full-data training took 51 seconds for Arm 0, about 2
hours per seed for Arm 1 and an estimated 11.9 hours for Arm 4. Arm 4 saves its
adapter only at the end, so an interrupted run starts again. Keep the laptop lid
open: `caffeinate -i` does not prevent sleep when it is closed.

## 3. Aggregate and plot

```bash
uv run python scripts/aggregate_results.py
uv run python scripts/build_production_table.py
uv run python scripts/generate_plots.py
```

These read the committed JSON files and need no dataset. The error analysis does
need the dataset and the saved full-data adapter, which is not tracked:

```bash
uv run python scripts/error_analysis_arm4.py \
    --adapter-path data/checkpoints/arm4/regime_full_seed0 --regime full --seed 0
```

## What has been checked

On 2026-12-28 a GitHub Linux runner downloaded the Platform issues, rebuilt
identical splits and reran Arm 0. Every accuracy figure was within 0.003 of the
published one. The tests, aggregation, cost table and plots were also run on
Linux. [Engineering](ENGINEERING.md#2-arm-0-from-the-raw-dataset) has the figures.

Arms 1 to 4 and `make download-full` were not rerun. The results of those arms
come from the original runs in the [experiment log](EXPERIMENT_LOG.md).
