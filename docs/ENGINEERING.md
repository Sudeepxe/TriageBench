# Engineering

How the code, the committed results and the dependencies are checked.
[Back to the documentation index](README.md)

## What runs, and when

```mermaid
flowchart LR
    PR["Pull request<br/>or push to main"] --> CI["ci.yml<br/>lint, types, tests,<br/>committed results"]
    PR --> SEC["security.yml<br/>CodeQL, package audit"]
    W["Every Monday"] --> SEC
    M["On request"] --> B["benchmark.yml<br/>Arm 0 from the<br/>public dataset"]
    D["Demo change<br/>on main"] --> H["deploy-demo.yml<br/>upload, then test<br/>the public page"]
```

| Workflow | Job | What it proves |
|---|---|---|
| [`ci.yml`](../.github/workflows/ci.yml) | Lint, types and committed results | Ruff and mypy pass, and the summaries and plots rebuild from the result files |
| | Tests | The suite passes on Python 3.11 and 3.13 with at least 90% line coverage of `src/` |
| | MLX tests | The LoRA code works on MLX's CPU build and the Arm 2 to 4 scripts load |
| | Demo | The page shows the committed results, its model agrees with scikit-learn, and it works in a browser |
| [`security.yml`](../.github/workflows/security.yml) | CodeQL | No known insecure pattern in the Python code, the demo's JavaScript or the workflows |
| | Known vulnerabilities | No unaccepted advisory affects a package in `uv.lock` |
| [`benchmark.yml`](../.github/workflows/benchmark.yml) | Arm 0 | The published Arm 0 accuracy can be reproduced from the raw data. It also trains the demo's model |
| [`deploy-demo.yml`](../.github/workflows/deploy-demo.yml) | Upload, then test | The public demo serves the files on `main` and works without an account |

CI installs exactly what `uv.lock` pins and fails if the lock is out of date. The
coverage figure counts `src/` only. The scripts run as separate processes in the
end-to-end test, so they are exercised but not counted.

## Test layers

| Layer | Files | Data |
|---|---|---|
| Unit | Parsing, splitting, metrics, prompts, policy, ranged download | Synthetic |
| Regression | Interrupted downloads, Deflate64 archives, download configuration | Synthetic |
| End to end | `test_pipeline_end_to_end.py`, from CSV to Arm 0 result files | Synthetic |
| Training smoke | A tiny BERT on the CPU, and LoRA layers on MLX | Random weights |
| Release integrity | Frozen split, long-tail policy, stored predictions, tracked files | Committed results |

Scores from synthetic data are never reported as results.

## Reproducing results

There are three levels, from cheapest to most complete.

### 1. Committed results are consistent

```bash
make verify-results
```

This takes seconds and needs no dataset. It rebuilds
`data_efficiency/summary.json` and `production/systems_summary.json` from the
per-run files. It also rescores the stored Arm 4 predictions, including both
bootstrap intervals. Every value must equal the committed one, apart from
rounding in the last digits.

It cannot rescore Arms 0 to 3, because their predictions were never stored.

### 2. Arm 0 from the raw dataset

```bash
make inspect-full       # 8 GB download; rewrites reports/phase1_platform.json
uv run python scripts/prepare_model_data.py \
    --input data/raw/platform_full.csv --output data/processed/platform_model_ready.jsonl \
    --headroom-report outputs/benchmark/headroom_gate.json
make benchmark-arm0     # writes only to outputs/benchmark/
```

The check passes when the rebuilt splits contain exactly the same issues as the
frozen ones, and all 16 accuracy figures are within ±0.005 of the published run.
That tolerance was set before the first rerun. Latency is printed but not
compared, because it belongs to the machine that measured it.

To run the same steps on GitHub, open the
[workflow page](https://github.com/Sudeepxe/TriageBench/actions/workflows/benchmark.yml)
and choose **Run workflow**, or add the `benchmark` label to a pull request. The
comparison appears in the run summary. It keeps metrics, issue ids and the [demo](../demo/README.md)'s
model with its 20 short sample issues, never the full dataset text.

**First run, 2026-12-28:** [passed](https://github.com/Sudeepxe/TriageBench/actions/runs/52335485060)
on a GitHub Linux runner (AMD EPYC 7763, 4 CPUs, 16 GB). The published run used an
Apple M5.

- The parsing reports for the sample and for all Platform issues were identical
  to the committed files, and so were the four splits.
- At 50 and 200 examples per class, all eight figures agreed to four decimals.
- At 1,000 per class and at full data, the largest difference was 0.0028.

| Full training data | Published | Rerun | Difference |
|---|---:|---:|---:|
| Macro-F1, in-distribution | 0.6295 | 0.6267 | -0.0028 |
| Macro-F1, temporal shift | 0.4261 | 0.4263 | +0.0002 |
| Micro-F1, in-distribution | 0.7399 | 0.7398 | -0.0001 |
| Micro-F1, temporal shift | 0.6126 | 0.6123 | -0.0004 |

The run took 65 minutes, 48 of them downloading and measuring the dataset. The
published figures stay as they are; this run only checks them.

### 3. The other arms

Arms 1 to 4 need hours on an Apple GPU, so no workflow reruns them.
[Reproducing the experiments](REPRODUCING.md) has the commands. Compare a new run
with its committed file by hand, and expect differences between seeds and
machines.

## Security

- **Packages:** `make audit` checks every pinned package, with all extras, against
  the public advisory databases. Exceptions are listed in the `Makefile` and
  explained in [SECURITY.md](../SECURITY.md).
- **Code:** CodeQL scans the Python code, the demo's JavaScript and the workflow
  files.
- **Workflows:** actions are pinned to full commit hashes and GitHub tokens are
  read-only, with two exceptions: uploading CodeQL findings, and the job that
  commits a retrained demo model to a labelled pull request.
- **Secrets:** there is one, `HF_TOKEN`. Only `deploy-demo.yml` reads it, only on
  `main`, and only in the step that uploads the demo.
- **Updates:** Dependabot proposes one grouped update a month for packages and one
  for actions, after a seven-day wait.

## Changing things safely

- **Update a package:** `uv lock --upgrade-package NAME`, then
  `make test verify-results audit`. If scikit-learn changes, rerun the benchmark,
  because Arm 0 depends on it.
- **Change parsing, splitting, scoring or Arm 0:** rerun the benchmark before
  merging.
- **Add a result:** the scripts record the commit, the split and the machine. Do
  not edit those fields.

## Known gaps

- Scikit-learn 1.10 deprecates the `C` setting that Arm 0 uses, and announces its
  removal in 1.14. `uv.lock` pins a working version, but an unpinned install will
  eventually need a code change.
- `configs/experiments.yaml` says Arms 0 and 1 were also scored on the
  500-example subset. They were not. The frozen file is left as it was, and
  [Limitations](LIMITATIONS.md) has the correct statement.
- The MLX tests use small synthetic layers on a CPU. No workflow uses an Apple
  GPU or loads the 1.5B model.
