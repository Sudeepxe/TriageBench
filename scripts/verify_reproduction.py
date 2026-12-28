#!/usr/bin/env python3
"""Check that the published results can be reproduced. Never writes to
reports/ and never changes a result: it only compares.

Two levels:

  artifacts  Needs no dataset. Rebuilds the derived summaries from the
             committed per-run JSON, and rescores the committed Arm 4
             predictions, then requires both to equal the committed values.

  arm0       Needs a fresh Arm 0 run on the real dataset. Requires the
             rebuilt splits to be identical to the frozen ones, and every
             accuracy figure to be within --tolerance of the published run.
             Latency and training time are reported but never compared,
             because they belong to the machine that measured them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from triagebench.evaluation.long_tail_policy import evaluate_with_policy, primary_macro_f1_metric  # noqa: E402
from triagebench.evaluation.metrics import bootstrap_ci, classification_report, micro_f1_metric  # noqa: E402

RESULTS = REPO_ROOT / "reports" / "results"
SPLIT_KEYS = ["train_ids", "val_ids", "test_in_distribution_ids", "test_temporal_shift_ids"]
TEST_SPLITS = ["test_in_distribution", "test_temporal_shift"]
METRICS = ["primary_macro_f1", "full_micro_f1"]
REGIMES = ["50", "200", "1000", "full"]
# Fixed before the first rerun. It allows for library and platform
# differences, and is far below the differences the project reports.
DEFAULT_TOLERANCE = 0.005


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def differences(expected: object, actual: object, path: str = "", rel_tol: float = 1e-12) -> list[str]:
    """Paths at which two JSON values differ. Floats may differ by rounding
    in the last digits, since summation order can vary by platform."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        for key in sorted(set(expected) | set(actual), key=str):
            here = f"{path}/{key}"
            if key not in expected or key not in actual:
                out.append(f"{here}: only in {'committed' if key in expected else 'rebuilt'}")
            else:
                out += differences(expected[key], actual[key], here, rel_tol)
        return out
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return [d for i, (e, a) in enumerate(zip(expected, actual, strict=True))
                for d in differences(e, a, f"{path}/{i}", rel_tol)]
    numbers = (int, float)
    if isinstance(expected, numbers) and isinstance(actual, numbers) and not isinstance(expected, bool):
        if abs(expected - actual) <= rel_tol * max(1.0, abs(expected)):
            return []
    elif expected == actual:
        return []
    return [f"{path}: committed {expected!r}, rebuilt {actual!r}"]


def check_derived_summaries() -> dict[str, list[str]]:
    """Rebuild both derived JSON files into a temporary directory."""
    jobs = {
        "data_efficiency/summary.json": "aggregate_results.py",
        "production/systems_summary.json": "build_production_table.py",
    }
    failures = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, script in jobs.items():
            out = Path(tmp) / Path(name).name
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / script), "--output", str(out)],
                cwd=REPO_ROOT, check=True, capture_output=True, text=True,
            )
            failures[f"rebuild {name}"] = differences(load(RESULTS / name), load(out))
    return failures


def check_arm4_predictions(results: Path = RESULTS) -> dict[str, list[str]]:
    """Rescore the only stored predictions with the shared scoring code."""
    stored = load(results / "arm4" / "predictions_regime_full_seed0.json")["splits"]
    failures = {}
    for split in TEST_SPLITS:
        labels, preds = stored[split]["labels"], stored[split]["predictions"]
        recorded = load(results / "arm4" / f"eval_regime_full_seed0_{split}.json")
        n = recorded["primary_macro_f1_bootstrap_ci"]["n_resamples"]
        rebuilt = {
            "policy_evaluation": evaluate_with_policy(labels, preds),
            "primary_macro_f1_bootstrap_ci": bootstrap_ci(labels, preds, primary_macro_f1_metric, n, seed=0),
            "full_micro_f1_bootstrap_ci": bootstrap_ci(labels, preds, micro_f1_metric, n, seed=0),
        }
        problems = differences({k: recorded[k] for k in rebuilt}, rebuilt)
        report = classification_report(labels, preds)
        problems += differences(stored[split]["confusion_matrix"], report.confusion_matrix, "/confusion_matrix")
        failures[f"rescore Arm 4 {split}"] = problems
    return failures


def compare_splits(committed: dict, rebuilt: dict) -> list[str]:
    return [
        f"{key}: {len(set(committed[key]) ^ set(rebuilt[key]))} ids differ"
        for key in SPLIT_KEYS
        if sorted(committed[key]) != sorted(rebuilt[key])
    ]


def compare_arm0(committed_dir: Path, fresh_dir: Path, tolerance: float) -> list[dict]:
    rows = []
    for regime in REGIMES:
        old, new = load(committed_dir / f"regime_{regime}.json"), load(fresh_dir / f"regime_{regime}.json")
        for split in TEST_SPLITS:
            for metric in METRICS:
                published = old[split]["policy_evaluation"][metric]
                rerun = new[split]["policy_evaluation"][metric]
                rows.append({
                    "regime": regime, "split": split, "metric": metric,
                    "published": published, "rerun": rerun, "difference": rerun - published,
                    "within_tolerance": abs(rerun - published) <= tolerance,
                })
    return rows


def arm0_markdown(rows: list[dict], fresh: dict, tolerance: float) -> str:
    lines = [
        "### Arm 0 reproduction",
        "",
        f"Commit `{fresh['git_commit']}`, {fresh['latency']['environment']}. Tolerance ±{tolerance}.",
        "",
        "| Examples per class | Split | Metric | Published | Rerun | Difference | Within tolerance |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    lines += [
        f"| {r['regime']} | {r['split']} | {r['metric']} | {r['published']:.4f} | {r['rerun']:.4f} "
        f"| {r['difference']:+.4f} | {'yes' if r['within_tolerance'] else '**no**'} |"
        for r in rows
    ]
    return "\n".join(lines) + "\n"


def report(failures: dict[str, list[str]]) -> int:
    for name, problems in failures.items():
        print(f"{'FAIL' if problems else 'ok  '} {name}")
        for problem in problems[:10]:
            print(f"       {problem}")
        if len(problems) > 10:
            print(f"       ... and {len(problems) - 10} more")
    return int(any(failures.values()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="level", required=True)
    sub.add_parser("artifacts", help="check committed results; needs no dataset")
    p = sub.add_parser("arm0", help="compare a fresh Arm 0 run with the published one")
    p.add_argument("--fresh-dir", required=True, type=Path, help="--output-dir of scripts/train_baseline.py")
    p.add_argument("--fresh-splits", required=True, type=Path, help="--output of scripts/build_splits.py")
    p.add_argument("--tolerance", default=DEFAULT_TOLERANCE, type=float)
    p.add_argument("--markdown", type=Path, help="also append the comparison table to this file")
    args = ap.parse_args()

    if args.level == "artifacts":
        return report({**check_derived_summaries(), **check_arm4_predictions()})

    rows = compare_arm0(RESULTS / "arm0", args.fresh_dir, args.tolerance)
    table = arm0_markdown(rows, load(args.fresh_dir / "regime_full.json"), args.tolerance)
    print(table)
    if args.markdown:
        with args.markdown.open("a", encoding="utf-8") as f:
            f.write(table)
    return report({
        "splits identical to the frozen splits": compare_splits(
            load(RESULTS / "splits" / "platform_splits.json"), load(args.fresh_splits)
        ),
        f"Arm 0 accuracy within ±{args.tolerance}": [
            f"{r['regime']} {r['split']} {r['metric']}: {r['difference']:+.4f}"
            for r in rows if not r["within_tolerance"]
        ],
    })


if __name__ == "__main__":
    sys.exit(main())
