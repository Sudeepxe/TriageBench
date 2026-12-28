"""Runs the real command-line pipeline, CSV to Arm 0 result files, on
synthetic reports. It checks that the stages fit together and that nothing
is written outside the paths given. Scores here mean nothing."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from triagebench.data.csv_parser import EXPECTED_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
WORDS = {
    "UI": "toolbar button icon theme menu",
    "Debug": "breakpoint thread suspend stepping launch",
    "SWT": "widget canvas scrollbar native paint",
}


def _run(script: str, *args: object) -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script), *map(str, args)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _write_csv(path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, escapechar="\\", doublequote=False)
        writer.writerow(EXPECTED_COLUMNS)
        n = 0
        for year in (2010, 2016):
            for i in range(40):
                for component, words in WORDS.items():
                    n += 1
                    row = dict.fromkeys(EXPECTED_COLUMNS, "")
                    row.update({
                        "ID": str(n), "Product": "Platform", "Component": component,
                        "Summary": f"{words} case{i}", "Description": f'Quoted "text", item {n}\nsecond line',
                        "Creation time": f"{year}-03-01T00:00:00Z", "Status": "CLOSED",
                    })
                    writer.writerow([row[c] for c in EXPECTED_COLUMNS])
        other = dict.fromkeys(EXPECTED_COLUMNS, "")
        other.update({"ID": "999", "Product": "JDT", "Component": "Core", "Summary": "not Platform"})
        writer.writerow([other[c] for c in EXPECTED_COLUMNS])


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipeline")
    _write_csv(tmp / "raw.csv")
    _run("prepare_model_data.py", "--input", tmp / "raw.csv", "--output", tmp / "ready.jsonl",
         "--headroom-report", tmp / "headroom.json")
    _run("build_splits.py", "--input", tmp / "ready.jsonl", "--output", tmp / "splits.json")
    _run("train_baseline.py", "--model-ready", tmp / "ready.jsonl", "--splits", tmp / "splits.json",
         "--output-dir", tmp / "arm0", "--bootstrap-resamples", 5)
    return tmp


def test_preparation_keeps_only_platform_issues(pipeline):
    rows = [json.loads(line) for line in (pipeline / "ready.jsonl").read_text().splitlines()]
    assert len(rows) == 240
    assert {r["component"] for r in rows} == set(WORDS)
    assert rows[0]["description"] == 'Quoted "text", item 1\nsecond line'


def test_splits_follow_the_frozen_boundary(pipeline):
    counts = json.loads((pipeline / "splits.json").read_text())["counts"]
    assert counts == {"train": 84, "val": 18, "test_in_distribution": 18, "test_temporal_shift": 120, "total": 240}


@pytest.mark.parametrize("regime", ["50", "200", "1000", "full"])
def test_each_training_size_writes_a_complete_result(pipeline, regime):
    result = json.loads((pipeline / "arm0" / f"regime_{regime}.json").read_text())
    assert result["n_train_examples"] == 84
    assert result["bootstrap_resamples"] == 5
    for split, n in [("test_in_distribution", 18), ("test_temporal_shift", 120)]:
        assert result[split]["policy_evaluation"]["full_n_examples"] == n
    assert result["git_commit"]


def test_measurements_are_attributed_to_this_machine(pipeline):
    from triagebench.utils.reproducibility import describe_machine

    result = json.loads((pipeline / "arm0" / "regime_full.json").read_text())
    assert result["latency"]["environment"].startswith(describe_machine())
    assert json.loads((pipeline / "headroom.json").read_text())["hardware"] == describe_machine()
