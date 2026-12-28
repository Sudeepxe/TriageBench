#!/usr/bin/env python3
"""Render the README figures from committed result artifacts.

Run from the repository root (needs the `plots` extra):

    uv run python docs/assets/readme/build_assets.py

Every plotted value is read from `reports/`; no result is typed in here.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "reports/results"
OUT = Path(__file__).resolve().parent
ID, SHIFT = "test_in_distribution", "test_temporal_shift"
REGIMES = ["50", "200", "1000", "full"]

THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e4e4e4",
              "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894"},
    "dark": {"bg": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2b3038",
             "blue": "#338ced", "orange": "#e76624", "aqua": "#00a888"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11,
})


def load(path: str) -> dict:
    return json.loads((RESULTS / path).read_text())


def scores(record: dict) -> dict:
    """Point estimates and bootstrap intervals from one evaluation record."""
    macro, micro = record["primary_macro_f1_bootstrap_ci"], record["full_micro_f1_bootstrap_ci"]
    return {
        "macro": (record["policy_evaluation"]["primary_macro_f1"], macro["ci_low"], macro["ci_high"]),
        "micro": (record["policy_evaluation"]["full_micro_f1"], micro["ci_low"], micro["ci_high"]),
    }


def full_data_runs() -> list[tuple[str, str, list[dict]]]:
    """(arm, evaluation set, one {split: scores} per seed), full-data regime."""
    arm0 = load("arm0/regime_full.json")
    arm1 = [load(f"arm1/regime_full_seed{s}.json") for s in range(3)]
    rows = [
        ("TF-IDF + LogReg", "full test splits", [{k: scores(arm0[k]) for k in (ID, SHIFT)}]),
        ("DistilBERT", "full test splits, 3 seeds", [{k: scores(r[k]) for k in (ID, SHIFT)} for r in arm1]),
        ("QLoRA Qwen2.5-1.5B", "500-example subset, 1 seed",
         [{k: scores(load(f"arm4/eval_regime_full_seed0_{k}.json")) for k in (ID, SHIFT)}]),
        ("LLM, engineered prompt", "500-example subset", [{k: scores(load(f"arm3/{k}.json")) for k in (ID, SHIFT)}]),
        ("LLM, naive prompt", "500-example subset", [{k: scores(load(f"arm2/{k}.json")) for k in (ID, SHIFT)}]),
    ]
    return rows


def style(ax, t: dict, grid: str | None) -> None:
    ax.set_facecolor(t["bg"])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(colors=t["muted"], length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=t["grid"], linewidth=1)


def save(fig, name: str, t: dict) -> None:
    fig.savefig(OUT / name, dpi=160, facecolor=t["bg"])
    plt.close(fig)
    print(f"Wrote {(OUT / name).relative_to(ROOT)}")


def hero() -> None:
    bg, ink, muted, line, blue, orange = "#0b1629", "#ffffff", "#a9b8d0", "#24385a", "#519ced", "#f47230"
    phase1 = json.loads((ROOT / "reports/phase1_platform.json").read_text())
    systems = load("production/systems_summary.json")["arms"]
    keys = ["arm0_tfidf_logreg", "arm1_distilbert", "arm4_qlora", "arm3_llm_engineered", "arm2_llm_naive"]

    fig = plt.figure(figsize=(16, 8), facecolor=bg)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1600)
    ax.set_ylim(800, 0)
    ax.axis("off")

    ax.text(80, 172, "Which model should\nroute the issue?", color=ink, fontsize=40, weight="bold",
            va="center", linespacing=1.15)
    ax.text(80, 330, "Five strategies, one frozen temporal split,\none laptop. Tested on the training period\n"
            "and on the years that followed it.", color=muted, fontsize=18, va="center", linespacing=1.45)
    stats = [
        (f"{phase1['rows']['total_rows_in_file']:,}", "Eclipse Platform issues"),
        (str(phase1["component_taxonomy"]["distinct_components"]), "components to choose from"),
        (f"{phase1['history']['post_filing_routing_label_instability_rate_pct']:.1f}%",
         "issues re-routed after filing"),
    ]
    for i, (value, label) in enumerate(stats):
        y = 484 + i * 88
        ax.plot([80, 80], [y - 28, y + 28], color=orange, linewidth=4, solid_capstyle="round")
        ax.text(104, y, value, color=ink, fontsize=26, weight="bold", va="center")
        ax.text(318, y, label, color=muted, fontsize=17, va="center")

    ax.add_patch(FancyBboxPatch((690, 70), 840, 660, boxstyle="round,pad=0,rounding_size=22",
                                facecolor="#11203a", edgecolor=line, linewidth=1.5))
    ax.text(730, 122, "Primary macro-F1, full training data", color=ink, fontsize=19, weight="bold", va="center")
    ax.scatter([738], [164], s=110, color=blue)
    ax.text(756, 164, "same period as training", color=muted, fontsize=14, va="center")
    ax.scatter([996], [164], s=110, color=orange)
    ax.text(1014, 164, "2015 onward (temporal shift)", color=muted, fontsize=14, va="center")
    ax.text(1490, 164, "median latency", color=muted, fontsize=14, va="center", ha="right")

    x0, x1, top = 1000, 1350, 0.7

    def px(v: float) -> float:
        return x0 + (x1 - x0) * v / top

    for v in (0, 0.2, 0.4, 0.6):
        ax.plot([px(v)] * 2, [200, 640], color=line, linewidth=1)
        ax.text(px(v), 662, f"{v:.1f}", color=muted, fontsize=13, ha="center", va="center")
    for i, ((name, evaluated, runs), key) in enumerate(zip(full_data_runs(), keys, strict=True)):
        y = 240 + i * 88
        a, b = (sum(r[k]["macro"][0] for r in runs) / len(runs) for k in (ID, SHIFT))
        ax.text(730, y - 11, name, color=ink, fontsize=15.5, weight="semibold", va="center")
        ax.text(730, y + 15, evaluated, color=muted, fontsize=12, va="center")
        ax.plot([px(a), px(b)], [y, y], color="#4a6188", linewidth=4, solid_capstyle="round")
        ax.scatter([px(b)], [y], s=190, color=orange, edgecolor="#11203a", linewidth=2, zorder=3)
        ax.scatter([px(a)], [y], s=190, color=blue, edgecolor="#11203a", linewidth=2, zorder=3)
        ms = systems[key]["p50_ms"]
        ax.text(1490, y, f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms", color=ink, fontsize=16, ha="right",
                va="center")
    ax.text(730, 702, "Point estimates; intervals are in the README. Latency on one Apple M5 laptop, unbatched.",
            color=muted, fontsize=12.5, va="center")
    fig.savefig(OUT / "hero.png", dpi=100, facecolor=bg)
    plt.close(fig)
    print("Wrote docs/assets/readme/hero.png")


def full_data_comparison(mode: str) -> None:
    t = THEMES[mode]
    rows = full_data_runs()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, facecolor=t["bg"])
    titles = {"macro": "Primary macro-F1 (20 classes, equal weight)", "micro": "Micro-F1, i.e. accuracy (21 classes)"}
    for ax, metric in zip(axes, titles, strict=True):
        style(ax, t, "x")
        for i, (_, _, runs) in enumerate(rows):
            for split, offset, color in ((ID, -0.17, t["blue"]), (SHIFT, 0.17, t["orange"])):
                for j, run in enumerate(runs):
                    y = i + offset + (j - (len(runs) - 1) / 2) * 0.11
                    v, lo, hi = run[split][metric]
                    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round")
                    ax.scatter([v], [y], s=26, color=color, edgecolor=t["bg"], linewidth=0.6, zorder=3)
        ax.set_xlim(0, 0.88)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_title(titles[metric], color=t["ink"], fontsize=12, weight="semibold", loc="left", pad=12)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{n}\n{e}" for n, e, _ in rows], color=t["ink"], fontsize=10)
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], color=t[c], marker="o", linewidth=2, label=label)
               for c, label in (("blue", "In-distribution test"), ("orange", "Temporal-shift test"))]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.19, 0.005), ncol=2, frameon=False,
               labelcolor=t["muted"], fontsize=10)
    fig.text(0.985, 0.03, "Lines: bootstrap 95% CI, one per seed", color=t["muted"], fontsize=9.5, ha="right")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, f"full-data-comparison-{mode}.png", t)


def dataset(mode: str) -> None:
    t = THEMES[mode]
    phase1 = json.loads((ROOT / "reports/phase1_platform.json").read_text())
    years = {int(k): v for k, v in phase1["creation_year_distribution"].items()}
    counts = phase1["component_taxonomy"]["counts"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.6), facecolor=t["bg"], width_ratios=(1.15, 1))
    style(left, t, "y")
    for year, n in years.items():
        left.bar(year, n, width=0.72, color=t["blue"] if year < 2015 else t["orange"])
    left.axvline(2014.5, color=t["muted"], linewidth=1.5, linestyle=(0, (6, 4)))
    left.text(2014.8, 14600, "Frozen boundary\n2015-01-01", color=t["muted"], fontsize=10, va="top")
    left.text(2014.2, 16100, "Train, validation, ID test", color=t["ink"], fontsize=10, ha="right")
    left.text(2014.8, 4000, "Temporal-shift test", color=t["ink"], fontsize=10)
    left.set_ylim(0, 17000)
    left.set_yticks([0, 5000, 10000, 15000], ["0", "5K", "10K", "15K"])
    left.set_xticks(range(2002, 2023, 4))
    left.set_title("Issues filed per year", color=t["ink"], fontsize=12, weight="semibold", loc="left", pad=12)
    style(right, t, None)
    names = [c.split("  (")[0] + (" (deprecated)" if "deprecated" in c else "") for c in counts]
    right.barh(range(len(names)), list(counts.values()), height=0.68, color=t["blue"])
    for i, n in enumerate(counts.values()):
        right.text(n + 500, i, f"{n:,}", color=t["muted"], fontsize=9, va="center")
    right.set_yticks(range(len(names)), names, fontsize=9, color=t["ink"])
    right.invert_yaxis()
    right.set_xticks([])
    right.set_xlim(0, 43000)
    right.set_title("Issues per component", color=t["ink"], fontsize=12, weight="semibold", loc="left", pad=12)
    fig.tight_layout(w_pad=3)
    save(fig, f"dataset-overview-{mode}.png", t)


def seed_stability(mode: str) -> None:
    t = THEMES[mode]
    arms = load("data_efficiency/summary.json")["arms"]
    series = [("arm0_tfidf_logreg", "TF-IDF + LogReg (full test split)", "blue", "o", -0.2),
              ("arm1_distilbert_finetune", "DistilBERT (full test split)", "orange", "s", 0.0),
              ("arm4_qlora_finetune", "QLoRA (500-example subset)", "aqua", "^", 0.2)]
    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=t["bg"])
    style(ax, t, "y")
    for key, label, color, marker, dx in series:
        for i, regime in enumerate(REGIMES):
            values = arms[key][regime][ID]["primary_macro_f1"]["values"]
            xs = [i + dx + (j - (len(values) - 1) / 2) * 0.05 for j in range(len(values))]
            ax.scatter(xs, values, s=75, color=t[color], marker=marker, edgecolor=t["bg"],
                       linewidth=1.2, zorder=3, label=label if i == 0 else None)
    low = min(arms["arm4_qlora_finetune"]["50"][ID]["primary_macro_f1"]["values"])
    ax.annotate(f"Collapsed run: macro-F1 {low:.3f}", (0.25, low), xytext=(0.32, low), color=t["ink"],
                fontsize=10, va="center")
    ax.set_xticks(range(4), [f"{'All data' if r == 'full' else r + ' per class'}\n"
                             f"{arms['arm0_tfidf_logreg'][r]['n_train_examples']:,} examples" for r in REGIMES])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 0.75)
    ax.set_title("In-distribution primary macro-F1, one mark per training run", color=t["ink"], fontsize=12,
                 weight="semibold", loc="left", pad=12)
    ax.legend(loc="lower right", facecolor=t["bg"], edgecolor=t["bg"], framealpha=1, labelcolor=t["muted"], fontsize=10)
    fig.tight_layout()
    save(fig, f"seed-stability-{mode}.png", t)


if __name__ == "__main__":
    hero()
    for theme in THEMES:
        full_data_comparison(theme)
        dataset(theme)
        seed_stability(theme)
