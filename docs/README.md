# TriageBench documentation

[Back to the project README](../README.md)

## Start here

- [Conclusion](CONCLUSION.md): the short answer, its uncertainty and what it means in production.
- [Results](RESULTS.md): all accuracy results by arm, training size and test split.
- [Limitations](LIMITATIONS.md): what the experiments cannot show.

## Understand the experiment

- [Methodology](METHODOLOGY.md): task, target label, splits, long-tail policy and leakage controls.
- [Dataset card](DATASET_CARD.md): source, license, required attribution and measured statistics.
- [Design decisions](DESIGN_DECISIONS.md): what was chosen, why, and what was later corrected.
- [Experiment log](EXPERIMENT_LOG.md): a dated record of every run, including failures.

## Go deeper

- [Error analysis](ERROR_ANALYSIS.md): per-class results and confusions for the QLoRA model.
- [Production analysis](PRODUCTION_ANALYSIS.md): latency, throughput, memory and training time.

## Run it yourself

- [Reproducing the experiments](REPRODUCING.md): data preparation, each model arm and the analysis steps.
- [Engineering](ENGINEERING.md): tests, CI, result checks and security scanning.
- [Demo](../demo/README.md): how the browser demo is built, checked and deployed.
- [Contributing](../CONTRIBUTING.md): checks to run and rules for changing results.

## README figures

The figures in `docs/assets/readme/` are drawn from the committed result files:

```bash
uv run python docs/assets/readme/build_assets.py
```
