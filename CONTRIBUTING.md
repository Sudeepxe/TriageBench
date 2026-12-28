# Contributing to TriageBench

Bug reports, documentation corrections and reproductions on other hardware are
all useful. For a larger change, please
[open an issue](https://github.com/Sudeepxe/TriageBench/issues) first.

## Set up and check your change

```bash
uv venv
uv pip install -e ".[dev,encoder,llm,plots]"
make test lint typecheck verify-results
```

The tests use synthetic data and need no dataset, GPU or credentials. Some are
skipped when MLX, CUDA, Apple's GPU backend or `7z` is unavailable.

## Protect the comparison

Results are comparable only because every arm follows the same rules.

- **Keep the frozen settings.** The split boundary, seed, long-tail policy and
  LLM evaluation subset in `configs/experiments.yaml` were fixed before the
  models they govern were tested.
- **Use only filing-time text.** Build model input with
  `build_filing_time_features()`. Status, resolution, history and comments leak
  the answer.
- **Share the scoring code.** Use `evaluate_with_policy()` and
  `primary_macro_f1_metric()` instead of recomputing metrics.
- **Report only real runs.** Commit the result JSON behind any new number, and
  mark anything missing as not measured.
- **Record failures.** Add new entries to `docs/EXPERIMENT_LOG.md` and correct
  old ones with a later entry.

Do not commit raw data, processed data or model checkpoints. The dataset is
licensed CC BY-SA 4.0 separately from this code.

## Pull requests

Keep each pull request to one change. Explain why it is needed, list the checks
you ran, and say which hardware produced any new measurement.
