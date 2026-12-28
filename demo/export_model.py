#!/usr/bin/env python3
"""Train Arm 0 as published and export it for the browser demo.

The published run did not save its model, so the demo needs a retrained one. This
script uses the same data, split, code and settings (C=10, chosen on validation
data in the published run), then writes three files the browser can read:

    model.json    classes, intercepts, scales and provenance
    vocab.txt     one n-gram per line, in feature order
    weights.b64   IDF weights (float32), then coefficients (int16), little-endian,
                  as base64 text. Hugging Face redirects binary files to another
                  domain, which the page's security policy blocks.

Coefficients are rounded to 16-bit integers to shrink the download. The test
splits are scored with the exported files, not with scikit-learn, so
`evaluation.json` describes the model that visitors actually use.

Run from the repository root after preparing the dataset (docs/REPRODUCING.md):

    uv run python demo/export_model.py
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from triagebench.evaluation.long_tail_policy import (  # noqa: E402
    evaluate_with_policy,
    full_micro_f1_report,
    primary_macro_f1_metric,
)
from triagebench.evaluation.metrics import bootstrap_ci, micro_f1_metric  # noqa: E402
from triagebench.models.baseline import BaselineConfig, combine_text, train_baseline  # noqa: E402
from triagebench.utils.reproducibility import describe_machine, get_git_commit, get_split_metadata  # noqa: E402

SPLITS = ("test_in_distribution", "test_temporal_shift")
INT16_MAX = 32767
SAMPLE_SEED = 0
SAMPLES_PER_SPLIT = 10
# Strings where Python and JavaScript text handling could plausibly differ.
TRICKY_TEXTS = [
    "",
    "!!! --- ???",
    "a b c",
    "NullPointerException in org.eclipse.swt.widgets.Table.setItemCount(Table.java:4242)",
    "ÜBERPRÜFUNG der Größe im Menü – naïve façade",
    "snake_case and __init__ x86_64 3.5M2 I20040325-1200",
    "日本語のメニューが表示されない SWT",
    "Tabs\tand\r\nWindows line endings\n\n\nin   the text editor",
]
# Keeps sample issues short and leaves out anything that points at a person.
PERSONAL = re.compile(
    r"@|https?://|www\.|\b(?:Created|Reported|Written|Submitted) by\b|\b(?:regards|thanks,|cheers)\b", re.IGNORECASE
)


def export_model(pipeline: Pipeline, out_dir: Path, provenance: dict) -> None:
    vectorizer, classifier = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    terms = [str(t) for t in vectorizer.get_feature_names_out()]
    if any("\n" in t for t in terms):
        raise ValueError("an n-gram contains a newline, so vocab.txt cannot store it")
    coef = classifier.coef_
    if coef.shape != (len(classifier.classes_), len(terms)) or len(classifier.classes_) < 3:
        raise ValueError(f"expected one weight row per class, got {coef.shape}")
    scales = np.abs(coef).max(axis=1) / INT16_MAX
    quantized = np.rint(coef / scales[:, None]).astype("<i2")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.txt").write_text("\n".join(terms) + "\n", encoding="utf-8")
    # Feature by feature, so scoring one n-gram reads one contiguous slice.
    weights = vectorizer.idf_.astype("<f4").tobytes() + quantized.T.tobytes()
    (out_dir / "weights.b64").write_text(base64.b64encode(weights).decode("ascii"), encoding="ascii")
    model = {
        "format": 1,
        "classes": [str(c) for c in classifier.classes_],
        "n_features": len(terms),
        "intercepts": [float(v) for v in classifier.intercept_],
        "scales": [float(v) for v in scales],
        **provenance,
    }
    (out_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


def score_exported(out_dir: Path, texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Predictions and probabilities computed from the exported files alone."""
    model = json.loads((out_dir / "model.json").read_text(encoding="utf-8"))
    terms = (out_dir / "vocab.txt").read_text(encoding="utf-8").split("\n")[:-1]
    raw = base64.b64decode((out_dir / "weights.b64").read_text(encoding="ascii"))
    n, classes = model["n_features"], model["classes"]
    idf = np.frombuffer(raw, "<f4", n).astype(float)
    coef = np.frombuffer(raw, "<i2", n * len(classes), offset=4 * n).reshape(n, -1) * np.array(model["scales"])

    counts = CountVectorizer(vocabulary=terms, ngram_range=(1, 2)).transform(texts).astype(float)
    counts.data = 1 + np.log(counts.data)
    weighted = counts.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    norms[norms == 0] = 1
    scores = (weighted @ coef) / norms[:, None] + np.array(model["intercepts"])
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    return [classes[i] for i in probabilities.argmax(axis=1)], probabilities


def evaluate(out_dir: Path, pipeline: Pipeline, texts: list[str], labels: list[str], resamples: int) -> dict:
    predictions, _ = score_exported(out_dir, texts)
    policy = evaluate_with_policy(labels, predictions)
    report = full_micro_f1_report(labels, predictions)
    same = sum(a == b for a, b in zip(predictions, pipeline.predict(texts), strict=True))
    return {
        "n": len(labels),
        "primary_macro_f1": policy["primary_macro_f1"],
        "full_micro_f1": policy["full_micro_f1"],
        "primary_macro_f1_bootstrap_ci": bootstrap_ci(
            labels, predictions, primary_macro_f1_metric, n_resamples=resamples
        ),
        "full_micro_f1_bootstrap_ci": bootstrap_ci(labels, predictions, micro_f1_metric, n_resamples=resamples),
        "per_class": report.per_class,
        "confusion_matrix": report.confusion_matrix,
        "n_same_as_unrounded_model": same,
    }


def pick_samples(rows: dict[str, dict], stored: dict) -> list[dict]:
    """Random short test issues that also have a stored QLoRA answer.

    The draw never looks at any prediction, so wrong answers are as likely to
    appear as the models make them.
    """
    samples = []
    for split in SPLITS:
        record = stored["splits"][split]
        qlora = dict(zip(record["ids"], record["predictions"], strict=True))
        eligible = []
        for issue_id in sorted(qlora, key=int):
            row = rows[issue_id]
            summary, description = row["summary"].strip(), row["description"].strip()
            short = 15 <= len(summary) <= 110 and 80 <= len(description) <= 600
            if short and not PERSONAL.search(f"{summary}\n{description}"):
                eligible.append(issue_id)
        for issue_id in random.Random(SAMPLE_SEED).sample(eligible, min(SAMPLES_PER_SPLIT, len(eligible))):
            row = rows[issue_id]
            samples.append(
                {
                    "id": issue_id,
                    "split": split,
                    "summary": row["summary"],
                    "description": row["description"],
                    "component": row["component"],
                    "qlora_prediction": qlora[issue_id],
                }
            )
    return samples


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-ready", default="data/processed/platform_model_ready.jsonl", type=Path)
    ap.add_argument("--splits", default="reports/results/splits/platform_splits.json", type=Path)
    ap.add_argument("--published", default="reports/results/arm0/regime_full.json", type=Path)
    ap.add_argument("--stored", default="reports/results/arm4/predictions_regime_full_seed0.json", type=Path)
    ap.add_argument("--output-dir", default="demo/site/model", type=Path)
    ap.add_argument("--fixture", default="demo/tests/parity.json", type=Path)
    ap.add_argument("--bootstrap-resamples", type=int, default=1000)
    args = ap.parse_args()

    with args.model_ready.open(encoding="utf-8") as lines:
        rows = {row["id"]: row for row in map(json.loads, lines)}
    splits = json.loads(args.splits.read_text())
    config = BaselineConfig(C=json.loads(args.published.read_text())["config"]["C"])

    def data(name: str) -> tuple[list[str], list[str]]:
        chosen = [rows[i] for i in splits[f"{name}_ids"]]
        return [combine_text(r["summary"], r["description"]) for r in chosen], [r["component"] for r in chosen]

    texts, labels = data("train")
    print(f"Training on {len(texts)} issues with C={config.C}...", flush=True)
    pipeline = train_baseline(texts, labels, config)
    provenance = {
        "source": "Arm 0 (TF-IDF + logistic regression) retrained for the demo; the published run saved no model",
        "n_train_examples": len(texts),
        "C": config.C,
        "trained_on": describe_machine(),
        "git_commit": get_git_commit(),
        "split": get_split_metadata(args.splits),
        "license": "CC-BY-SA-4.0",
        "dataset": "Eclipse issue report dataset, Noelia López Durán, doi:10.5281/zenodo.15348468, v1.0.1",
    }
    export_model(pipeline, args.output_dir, provenance)

    evaluation = {}
    for split in SPLITS:
        evaluation[split] = evaluate(args.output_dir, pipeline, *data(split), resamples=args.bootstrap_resamples)
        result = evaluation[split]
        print(
            f"{split}: macro-F1 {result['primary_macro_f1']:.4f}, micro-F1 {result['full_micro_f1']:.4f}, "
            f"{result['n_same_as_unrounded_model']}/{result['n']} answers unchanged by rounding"
        )
    write_json(args.output_dir / "evaluation.json", evaluation)

    samples = pick_samples(rows, json.loads(args.stored.read_text()))
    write_json(args.output_dir / "samples.json", samples)

    # Expected answers from scikit-learn itself, for the JavaScript tests.
    parity_texts = [combine_text(s["summary"], s["description"]) for s in samples] + TRICKY_TEXTS
    expected = pipeline.predict_proba(parity_texts)
    write_json(
        args.fixture,
        [
            {"text": text, "probabilities": [round(float(p), 6) for p in row]}
            for text, row in zip(parity_texts, expected, strict=True)
        ],
    )
    print(f"Wrote the model, evaluation and {len(samples)} sample issues to {args.output_dir}")


if __name__ == "__main__":
    main()
