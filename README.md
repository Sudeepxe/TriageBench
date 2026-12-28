<div align="center">

<img src="docs/assets/readme/logo.svg" alt="TriageBench logo: one report routed to one of several components" width="112">

# TriageBench

**When is a fine-tuned LLM worth it for issue routing?**

A reproducible benchmark that routes software issues to the right component with<br />
classical ML, a fine-tuned encoder, a prompted small LLM and a QLoRA fine-tune,<br />
then tests each one on issues filed years after its training data.

[![Version](https://img.shields.io/github/v/tag/Sudeepxe/TriageBench?style=flat-square&label=version)](https://github.com/Sudeepxe/TriageBench/tags)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/code-MIT-f4c430?style=flat-square)](LICENSE)
[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.15348468-1682D4?style=flat-square)](https://zenodo.org/doi/10.5281/zenodo.15348468)

[Results](#results-and-benchmarks) · [Quick start](#quick-start) · [Architecture](#system-architecture) · [Limitations](#limitations) · [Documentation](docs/README.md)

[<img src="docs/assets/readme/live-demo.svg" alt="Live Demo: try TriageBench in your browser" height="44">](https://sudeepxe12-triagebench.static.hf.space)<br />
<sub>A small model runs live in your browser. The larger models' results are stored. No account needed.</sub>

<img src="docs/assets/readme/hero.png" alt="Primary macro-F1 at full training data for five approaches, in-distribution and under temporal shift, with median latency. TF-IDF 0.63 and 0.43 at 0.21 ms; DistilBERT 0.61 and 0.44 at 6.83 ms; QLoRA 0.63 and 0.47 at 218 ms; engineered prompt 0.17 and 0.20 at 147 ms; naive prompt 0.13 and 0.22 at 152 ms." width="1000">

<br />

<sub>Status: v1.0.0, experiments complete. Arms 0 to 4 were evaluated; the planned frontier-API arm was not run.</sub>

</div>

## Overview

Large issue trackers depend on someone sending each new report to the right
component. TriageBench asks which kind of model should do that job once
accuracy, labelled data, drift over time, latency and training cost are all
counted.

It compares five approaches on 122,496 Eclipse Platform issues across 21
components. All of them share the same frozen splits, input fields and scoring
code, and everything ran on one Apple M5 laptop with no paid compute or API use.

What the evidence shows:

- **Averaged over components: no clear winner.** With all the training data, TF-IDF,
  DistilBERT and QLoRA reach primary macro-F1 of 0.61 to 0.63, with overlapping
  intervals.
- **Overall accuracy: DistilBERT beats TF-IDF.** Its micro-F1 is 0.810 against
  0.740, and their intervals do not overlap.
- **Prompting alone falls far short.** Without fine-tuning, the same 1.5B model
  scores 0.13 to 0.17 macro-F1 on the in-distribution test.
- **Time hurts every trained model.** Each loses 0.15 to 0.20 macro-F1 on issues
  filed from 2015 onward.
- **Latency varies about a thousandfold.** The median runs from 0.21 ms
  for TF-IDF to 218 ms for QLoRA.

No arm is declared best. The [conclusion](docs/CONCLUSION.md) explains which
requirements would favour each one.

## Key features

| Implemented | How it works |
|---|---|
| Five evaluated model arms | TF-IDF, DistilBERT, two prompting styles and QLoRA, each writing JSON results |
| Temporal-shift test | Trains on issues filed before 2015 and tests on later ones |
| Leakage controls | One function builds model input from `Summary` and `Description` only, and a test enforces it |
| Duplicate-safe splits | Reports with identical text always stay in the same split |
| Fixed long-tail policy | Rare classes are reported separately, never dropped or merged |
| Uncertainty | 1,000-resample bootstrap intervals, and three seeds for most trained runs |
| Traceable results | Each arm's result files record the split and the git commit |
| Selective download | Fetches only the Platform file from the 17.2 GB archive, and can resume |

**Not implemented:** the frontier-API arm. No result for it exists or is implied.

## System architecture

```mermaid
flowchart TD
    Z["Zenodo archive<br/>17.2 GB, 9 projects"] -->|"HTTP range requests + 7z"| P["Platform CSV<br/>122,496 issues"]
    P --> I["inspect_phase1.py<br/>schema and data checks"]
    P --> M["prepare_model_data.py<br/>filing-time text + label"]
    M --> S["build_splits.py<br/>frozen temporal split"]
    S --> A0["Arm 0<br/>TF-IDF + LogReg"]
    S --> A1["Arm 1<br/>DistilBERT"]
    S --> A23["Arms 2 and 3<br/>prompted Qwen2.5-1.5B"]
    S --> A4["Arm 4<br/>QLoRA Qwen2.5-1.5B"]
    A0 --> E["Shared evaluation<br/>long-tail policy + bootstrap"]
    A1 --> E
    A23 --> E
    A4 --> E
    E --> J["reports/results/*.json"]
    J --> R["Aggregation, cost table, plots"]
```

Scripts in `scripts/` run each stage, and the logic they share lives in
`src/triagebench/`. Stages communicate through files, so each can be rerun on
its own.

### How the data is split

```mermaid
flowchart LR
    ALL["122,496 issues"] --> G["Group identical reports"]
    G --> B{"Earliest copy filed<br/>before 2015-01-01?"}
    B -->|yes| O["Older era"]
    B -->|no| T["Temporal-shift test<br/>18,590"]
    O --> TR["Train<br/>72,736"]
    O --> V["Validation<br/>15,585"]
    O --> ID["In-distribution test<br/>15,585"]
```

Ten groups of identical reports crossed the 2015 boundary. Each went to the
older side as a unit, so a few later copies are not in the temporal test.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| Classical ML | scikit-learn |
| Encoder fine-tuning | PyTorch, Hugging Face Transformers |
| Small LLM and QLoRA | MLX, mlx-lm, Qwen2.5-1.5B-Instruct (4-bit) |
| Data and plots | NumPy, Requests, PyYAML, Matplotlib |
| Development | uv, pytest, Ruff, GitHub Actions |

## Installation

**You need** Python 3.11 or newer, [uv](https://github.com/astral-sh/uv) and Git.
Rebuilding the dataset also needs `7z` (`brew install p7zip` on macOS).
Arms 2 to 4 need Apple Silicon, because `mlx-lm` is installed only on macOS.

```bash
git clone https://github.com/Sudeepxe/TriageBench.git
cd TriageBench
uv venv
uv pip install -e ".[dev,encoder,llm,plots]"
make test lint
```

The full environment took 6.4 GB on Linux. To run only the tests, `make setup`
is enough; the encoder tests are then skipped because PyTorch is missing.

## Quick start

### Rebuild the results tables without the dataset

The result files are committed, so the summary, cost table and plots can be
regenerated in seconds:

```bash
uv run python scripts/aggregate_results.py
uv run python scripts/build_production_table.py
uv run python scripts/generate_plots.py
```

The first command prints a summary that includes:

```text
arm0_tfidf_logreg:
     50/class (n_seeds=1): test_ID=0.3955+/-0.0000  test_shift=0.2954+/-0.0000
    200/class (n_seeds=1): test_ID=0.4990+/-0.0000  test_shift=0.3649+/-0.0000
   1000/class (n_seeds=1): test_ID=0.5747+/-0.0000  test_shift=0.3980+/-0.0000
   full/class (n_seeds=1): test_ID=0.6295+/-0.0000  test_shift=0.4261+/-0.0000
```

The regenerated JSON matches the committed files exactly. The plot files can
differ in bytes between Matplotlib versions.

### Train a toy classifier

This uses four made-up reports to show the API. It says nothing about accuracy.

```python
from triagebench.models.baseline import combine_text, predict, train_baseline

reports = [
    ("Toolbar icons overlap in dark theme", "Buttons in the main toolbar are drawn on top of each other.", "UI"),
    ("Toolbar button tooltip never closes", "Hover over a toolbar button and move away.", "UI"),
    ("Breakpoint is ignored in debug session", "Launch in debug mode; the breakpoint is skipped.", "Debug"),
    ("Debug view loses the suspended thread", "Suspend at a breakpoint, then step over.", "Debug"),
]
model = train_baseline(
    [combine_text(summary, description) for summary, description, _ in reports],
    [component for _, _, component in reports],
)
print(predict(model, [combine_text("Breakpoint not hit when stepping", "Debug session steps past it.")])[0])
# Debug
```

### Run the experiments

This downloads about 8 GB and writes a 15 GB CSV.

```bash
make inspect-full
uv run python scripts/prepare_model_data.py \
    --input data/raw/platform_full.csv --output data/processed/platform_model_ready.jsonl
uv run python scripts/build_splits.py
uv run python scripts/train_baseline.py --output-dir /tmp/arm0
```

The last command trains the TF-IDF arm and keeps its output away from the
committed results. [Reproducing the experiments](docs/REPRODUCING.md) covers the
other arms, expected run times and how to compare your run with the published
one.

## Visual showcase

### Accuracy depends on which question you ask

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/full-data-comparison-dark.png">
  <img src="docs/assets/readme/full-data-comparison-light.png" alt="Primary macro-F1 and micro-F1 with bootstrap 95% intervals for five arms on both test splits. The three trained arms overlap on macro-F1; DistilBERT is clearly above TF-IDF on micro-F1." width="900">
</picture>

Macro-F1 gives every component equal weight, and there the three trained arms
overlap. Micro-F1 counts every issue equally, and there DistilBERT is ahead of
TF-IDF on both test splits.

### More labels change the ranking

<img src="reports/results/plots/data_efficiency_curves.png" alt="Primary macro-F1 against training examples for TF-IDF, DistilBERT and QLoRA, in-distribution and under temporal shift." width="900">

TF-IDF leads at 50 examples per class. QLoRA has the highest estimate at 1,000
per class and then levels off. The green band shows how uncertain its
500-example evaluation is.

### One fine-tuning run in three collapsed at 50 examples per class

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/seed-stability-dark.png">
  <img src="docs/assets/readme/seed-stability-light.png" alt="Every training run's in-distribution macro-F1 by data regime. One QLoRA run at 50 examples per class scores 0.024 while the other two score about 0.30." width="900">
</picture>

One QLoRA seed predicted "Doc" for almost everything and scored 0.024. The
other two scored about 0.30. A single-seed experiment would have missed this.

### Where the QLoRA model goes wrong

<img src="reports/results/plots/arm4_confusion.png" alt="Row-normalised confusion matrices for the QLoRA model on both 500-example test subsets, ten most frequent classes." width="900">

After 2015, 23 of the 55 `IDE` issues in the test subset were sent to `UI`, and
only 5% were routed correctly. The [error analysis](docs/ERROR_ANALYSIS.md) has
per-class figures and examples.

## Project structure

```text
TriageBench/
├── configs/                  Frozen dataset, split, model and hardware settings
├── demo/                     Browser demo, its tests and build scripts
├── docs/                     Methodology, results, analysis and experiment log
│   └── assets/readme/        README figures and the script that builds them
├── reports/                  Dataset measurements
│   └── results/              Result JSON for each arm, frozen splits and plots
├── scripts/                  Command-line entry points for every stage
├── src/triagebench/
│   ├── data/                 CSV parsing, remote ZIP reading, splitting
│   ├── evaluation/           Metrics, bootstrap intervals, long-tail policy
│   ├── models/               TF-IDF baseline, prompts, QLoRA configuration
│   └── utils/                Git commit and split metadata
├── tests/                    Unit, end-to-end, smoke and release-integrity tests
├── Makefile                  Setup, test, lint and data shortcuts
└── pyproject.toml            Dependencies and tool settings
```

`src/triagebench/benchmarking/` and `src/triagebench/economics/` are empty
placeholders. Raw data and model checkpoints go in `data/`, which is not tracked.

## Technical implementation

### Dataset

The data is the Platform portion of the
[Eclipse Issue Report Dataset](https://zenodo.org/doi/10.5281/zenodo.15348468),
version 1.0.1, covering issues filed from 2001-10-11 to 2022-04-12.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/dataset-overview-dark.png">
  <img src="docs/assets/readme/dataset-overview-light.png" alt="Issues filed per year with the 2015 split boundary, and issues per component from UI with 37,307 down to Incubator with 15." width="900">
</picture>

The target is the component where each issue finally settled. That label changed
at least once for 17.81% of issues, so some errors cannot be avoided from the
original text alone. The [dataset card](docs/DATASET_CARD.md) has the full
measurements.

### Preprocessing

The parser handles the export's non-standard escaping and rejects unexpected
headers. Models receive the summary and description as written, with no fields
added after filing.

### Model arms

| Arm | Model | Setup |
|---|---|---|
| 0 | TF-IDF + logistic regression | Unigrams and bigrams, 50,000 features, balanced class weights, `C=10` chosen on validation data |
| 1 | DistilBERT-base-uncased | 3 epochs, batch 16, learning rate 2e-5, 256 tokens |
| 2 | Qwen2.5-1.5B-Instruct, 4-bit | Naive prompt with no class list |
| 3 | Same model | Engineered prompt listing all 21 components |
| 4 | QLoRA on the same model | Rank 8, all 28 layers, 3 epochs, effective batch 16, learning rate 1e-4 |
| 5 | Frontier API | **Not evaluated** |

DistilBERT replaced ModernBERT-base, which was too slow on this laptop. The
[design decisions](docs/DESIGN_DECISIONS.md) record why.

### Experimental method

- **Training sizes:** up to 50, 200 or 1,000 examples per class, and all 72,736.
- **Seeds:** three for Arms 1 and 4, except one for Arm 4 at full data. Seeds
  change the training run, not which examples are sampled.
- **Primary macro-F1:** the average over the 20 components with at least 50
  issues in the whole dataset. `Incubator`, with 15, is reported separately.
- **Micro-F1:** accuracy over all 21 components.
- **LLM outputs:** answers that match no component count as wrong.
- **Fixed in advance:** the split and long-tail policy were set before any model
  was trained.

The [methodology](docs/METHODOLOGY.md) gives the reasoning behind each choice.

## Results and benchmarks

### Accuracy with full training data

ID is the in-distribution test and shift is the temporal-shift test. Intervals are
bootstrap 95%, and `±` is the standard deviation over three seeds.

| Arm | Macro-F1, ID | Macro-F1, shift | Micro-F1, ID | Micro-F1, shift | Tested on |
|---|---:|---:|---:|---:|---|
| 0 TF-IDF | 0.630<br />[0.593, 0.657] | 0.426<br />[0.414, 0.460] | 0.740 | 0.613 | Full splits |
| 1 DistilBERT | 0.612 ± 0.020 | 0.445 ± 0.003 | 0.810 | 0.678 | Full splits |
| 2 Naive prompt | 0.128<br />[0.088, 0.169] | 0.225<br />[0.119, 0.276] | 0.166 | 0.188 | 500 per split |
| 3 Engineered prompt | 0.166<br />[0.116, 0.212] | 0.200<br />[0.117, 0.283] | 0.204 | 0.268 | 500 per split |
| 4 QLoRA, 1 seed | 0.626<br />[0.569, 0.705] | 0.472<br />[0.401, 0.588] | 0.772 | 0.690 | 500 per split |

Arms 2 to 4 were scored on 500 examples per split because generation is slow, so
their estimates are less precise than those of Arms 0 and 1.

### Macro-F1 by amount of training data

In-distribution test:

| Examples per class | Training examples | TF-IDF | DistilBERT | QLoRA |
|---|---:|---:|---:|---:|
| 50 | 985 | 0.396 | 0.167 ± 0.008 | 0.212 ± 0.133 |
| 200 | 3,412 | 0.499 | 0.418 ± 0.011 | 0.470 ± 0.027 |
| 1,000 | 15,614 | 0.575 | 0.534 ± 0.004 | 0.627 ± 0.029 |
| All | 72,736 | 0.630 | 0.612 ± 0.020 | 0.626 (1 seed) |

### Speed and training cost

All figures come from one Apple M5 MacBook Pro with 16 GB of memory.

| Arm | Median latency | 95th percentile | Active training time, full data |
|---|---:|---:|---:|
| 0 TF-IDF | 0.21 ms | 0.33 ms | 51 s |
| 1 DistilBERT | 6.83 ms | 10.33 ms | about 2 h per seed (estimate) |
| 2 Naive prompt | 151.8 ms | 197.6 ms | none |
| 3 Engineered prompt | 146.6 ms | 188.2 ms | none |
| 4 QLoRA | 218.4 ms | 304.5 ms | about 11.9 h (estimate) |

The estimates correct for the laptop sleeping during long runs. The
[production analysis](docs/PRODUCTION_ANALYSIS.md) covers throughput, memory and
serving cost.

## Configuration

| File | Controls |
|---|---|
| [`configs/dataset.yaml`](configs/dataset.yaml) | Dataset version, checksums and parsing rules |
| [`configs/experiments.yaml`](configs/experiments.yaml) | Split, long-tail policy, training sizes, seeds and LLM evaluation |
| [`configs/models.yaml`](configs/models.yaml) | Record of each arm as it was run |
| [`configs/hardware.yaml`](configs/hardware.yaml) | Record of the machine used |

No environment variables are needed. [`.env.example`](.env.example) lists names
reserved for the unimplemented frontier arm, plus an optional Hugging Face token
that the project's own code does not read.

## Testing

```bash
make test             # pytest
make lint typecheck   # Ruff and mypy
make verify-results   # rebuild and rescore the committed results
```

The tests cover parsing, splitting, leakage controls, metrics, prompts, the
dataset download, the pipeline from CSV to Arm 0 results, and the integrity of
the committed results. None of them need the dataset or a GPU.

GitHub Actions runs all of this on every pull request, on Python 3.11 and 3.13,
with the MLX tests on a CPU. On Linux, checked on 2026-12-28, 156 tests
passed and 7 were skipped because they need MLX, CUDA or Apple's GPU backend.

A separate workflow scans the code and the locked dependencies for known
vulnerabilities. Another reruns Arm 0 from the public dataset on request. Its
first run, on 2026-12-28, rebuilt identical splits and matched every published
accuracy figure to within 0.003. See [Engineering](docs/ENGINEERING.md).

## Roadmap

**Completed in v1.0.0**

- Dataset extraction, checks and frozen splits
- Arms 0 to 4, aggregation, cost analysis and QLoRA error analysis

**In progress**

- Nothing at present

**Not started**

These are gaps the project has documented, with no dates set.

- Frontier-API reference arm
- Saved predictions for Arms 0 and 1, which would allow paired tests between arms
- More seeds for QLoRA at full data

## Limitations

- **Unequal test sets.** Arms 2 to 4 use 500 examples per split, while Arms 0
  and 1 use every test example. Paired significance tests were not possible.
- **One seed for QLoRA at full data**, so its run-to-run variation there is unknown.
- **Little evidence on the rarest class.** The full test splits contain five
  `Incubator` issues between them, and the 500-example subsets contain none.
- **No large-model reference**, because the frontier arm was not run.
- **DistilBERT is a substitute** for the encoder first planned. A stronger one
  could score differently.
- **TF-IDF tuning used all the training data.** Its `C` value was chosen once
  and reused at the smaller sizes, which may favour it there.
- **Noisy labels.** 17.81% of issues changed component after filing.
- **One laptop, one product.** Timings and accuracy may not carry over to other
  hardware or issue trackers.

The full list is in [Limitations](docs/LIMITATIONS.md).

## Documentation

| Read this | To learn |
|---|---|
| [Conclusion](docs/CONCLUSION.md) | What the evidence supports and when each model makes sense |
| [Results](docs/RESULTS.md) | Every arm, training size and caveat |
| [Methodology](docs/METHODOLOGY.md) | Task, splits, metrics and leakage controls |
| [Reproducing](docs/REPRODUCING.md) | The full pipeline, step by step |
| [Error analysis](docs/ERROR_ANALYSIS.md) | Where the QLoRA model fails |
| [Production analysis](docs/PRODUCTION_ANALYSIS.md) | Latency, memory, training time and cost |
| [Engineering](docs/ENGINEERING.md) | Tests, CI, result checks and security scanning |
| [Experiment log](docs/EXPERIMENT_LOG.md) | Every run, including failures and corrections |

The [documentation index](docs/README.md) lists the rest.

External references: [dataset record](https://zenodo.org/doi/10.5281/zenodo.15348468) ·
[Issuex extractor](https://github.com/diverso-lab/Issuex) ·
[DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) ·
[Qwen2.5 4-bit model](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit)

## Contributing

Bug reports, corrections and reproductions on other hardware are welcome. Read
[CONTRIBUTING.md](CONTRIBUTING.md) first: the splits and evaluation policy are
frozen, and results must come from real runs.

## License

The code and documentation are under the [MIT license](LICENSE). The dataset is
by Noelia López Durán (Universidad de Sevilla), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and is not
included in this repository. Anything derived from it keeps those share-alike
terms.
