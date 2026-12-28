#!/usr/bin/env python3
"""Collect the published results that the demo shows into one small JSON file.

Every value is copied from `reports/`; none is typed in here. Uses only the
standard library.

    python demo/build_results.py           # write demo/site/data/results.json
    python demo/build_results.py --check   # fail if that file is out of date
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/results"
OUT = ROOT / "demo/site/data/results.json"
SPLITS = ("test_in_distribution", "test_temporal_shift")
REGIMES = ("50", "200", "1000", "full")
METRICS = {
    "macro_f1": ("primary_macro_f1", "primary_macro_f1_bootstrap_ci"),
    "micro_f1": ("full_micro_f1", "full_micro_f1_bootstrap_ci"),
}


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def one_run(record: dict) -> dict:
    """Scores from a single run, with its bootstrap 95% interval."""
    out = {}
    for name, (key, interval) in METRICS.items():
        ci = record[interval]
        out[name] = {"value": record["policy_evaluation"][key], "low": ci["ci_low"], "high": ci["ci_high"]}
    return out


def seed_runs(records: list[dict]) -> dict:
    """Mean over seeds, plus and minus one standard deviation."""
    out = {}
    for name, (key, _) in METRICS.items():
        values = [r["policy_evaluation"][key] for r in records]
        centre, spread = mean(values), stdev(values)
        out[name] = {"value": centre, "low": centre - spread, "high": centre + spread, "sd": spread}
    return out


def build() -> dict:
    systems = load("production/systems_summary.json")["arms"]
    summary = load("data_efficiency/summary.json")["arms"]
    platform = json.loads((ROOT / "reports/phase1_platform.json").read_text(encoding="utf-8"))
    frozen = load("splits/platform_splits.json")

    arm0 = load("arm0/regime_full.json")
    arm1 = [load(f"arm1/regime_full_seed{seed}.json") for seed in range(3)]
    scores = {
        "arm0": {s: one_run(arm0[s]) for s in SPLITS},
        "arm1": {s: seed_runs([r[s] for r in arm1]) for s in SPLITS},
        "arm4": {s: one_run(load(f"arm4/eval_regime_full_seed0_{s}.json")) for s in SPLITS},
        "arm3": {s: one_run(load(f"arm3/{s}.json")) for s in SPLITS},
        "arm2": {s: one_run(load(f"arm2/{s}.json")) for s in SPLITS},
    }
    described = [
        ("arm0", "arm0_tfidf_logreg", "TF-IDF + logistic regression", "Full test splits", "bootstrap 95% interval"),
        ("arm1", "arm1_distilbert", "DistilBERT", "Full test splits, 3 seeds", "± 1 standard deviation over 3 seeds"),
        ("arm4", "arm4_qlora", "QLoRA Qwen2.5-1.5B", "500 issues per split, 1 seed", "bootstrap 95% interval"),
        ("arm3", "arm3_llm_engineered", "Qwen2.5-1.5B, engineered prompt", "500 issues per split",
         "bootstrap 95% interval"),
        ("arm2", "arm2_llm_naive", "Qwen2.5-1.5B, naive prompt", "500 issues per split", "bootstrap 95% interval"),
    ]
    arms = [
        {
            "id": arm,
            "name": name,
            "tested_on": tested_on,
            "interval": interval,
            "scores": scores[arm],
            "latency_ms": {"p50": systems[key]["p50_ms"], "p95": systems[key]["p95_ms"]},
            "throughput_per_sec": systems[key]["throughput_per_sec"],
        }
        for arm, key, name, tested_on, interval in described
    ]

    efficiency = []
    for arm, key in (("arm0", "arm0_tfidf_logreg"), ("arm1", "arm1_distilbert_finetune"),
                     ("arm4", "arm4_qlora_finetune")):
        points = []
        for regime in REGIMES:
            record = summary[key][regime]
            points.append({
                "per_class": regime,
                "n_train": record["n_train_examples"],
                "n_seeds": record["n_seeds"],
                "macro_f1": {
                    s: {"value": record[s]["primary_macro_f1"]["mean"], "sd": record[s]["primary_macro_f1"]["stdev"]}
                    for s in SPLITS
                },
            })
        efficiency.append({"id": arm, "points": points})

    stored = load("arm4/predictions_regime_full_seed0.json")["splits"]
    qlora = {s: {k: stored[s][k] for k in ("per_class", "confusion_matrix")} | {"n": len(stored[s]["ids"])}
             for s in SPLITS}

    counts = platform["component_taxonomy"]["counts"]
    return {
        "arms": arms,
        "efficiency": efficiency,
        "qlora_confusion": qlora,
        "dataset": {
            "n_issues": platform["rows"]["scoped_rows_after_product_filter"],
            "components": counts,
            "per_year": platform["creation_year_distribution"],
            "relabelled_pct": platform["history"]["post_filing_routing_label_instability_rate_pct"],
            "boundary": frozen["boundary_date"][:10],
            "splits": {name: len(frozen[f"{name}_ids"]) for name in ("train", "val", *SPLITS)},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed file instead of writing it")
    args = ap.parse_args()
    built = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if not args.check:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(built, encoding="utf-8")
        print(f"Wrote {OUT.relative_to(ROOT)}")
    elif not OUT.exists() or OUT.read_text(encoding="utf-8") != built:
        sys.exit(f"{OUT.relative_to(ROOT)} is out of date. Run: python demo/build_results.py")
    else:
        print("The demo's results match reports/.")


if __name__ == "__main__":
    main()
