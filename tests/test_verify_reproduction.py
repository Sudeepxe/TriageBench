"""The reproduction checker must fail when results differ, not just pass
when they agree."""

import copy
import importlib.util
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("verify_reproduction", REPO_ROOT / "scripts" / "verify_reproduction.py")
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

ARM0 = verify.RESULTS / "arm0"


def test_committed_artifacts_are_consistent():
    failures = {**verify.check_derived_summaries(), **verify.check_arm4_predictions()}
    assert failures and not any(failures.values()), failures


def test_differences_reports_changed_missing_and_reordered_values():
    a = {"x": 1.0, "y": [1, 2], "z": {"k": "v"}}
    assert verify.differences(a, copy.deepcopy(a)) == []
    assert verify.differences(a, {**a, "x": 1.0 + 1e-15}) == []
    assert len(verify.differences(a, {**a, "x": 1.001})) == 1
    assert len(verify.differences(a, {**a, "y": [2, 1]})) == 2
    assert len(verify.differences(a, {**a, "y": [1]})) == 1
    assert len(verify.differences(a, {"x": 1.0, "y": [1, 2]})) == 1
    assert len(verify.differences({"flag": True}, {"flag": 1.5})) == 1


def test_a_changed_prediction_is_detected(tmp_path):
    shutil.copytree(verify.RESULTS / "arm4", tmp_path / "arm4")
    path = tmp_path / "arm4" / "predictions_regime_full_seed0.json"
    data = json.loads(path.read_text())
    split = data["splits"]["test_in_distribution"]
    i = next(i for i, (t, p) in enumerate(zip(split["labels"], split["predictions"], strict=True)) if t == p)
    split["predictions"][i] = "__UNPARSEABLE__"
    path.write_text(json.dumps(data))

    failures = verify.check_arm4_predictions(tmp_path)
    assert failures["rescore Arm 4 test_in_distribution"]
    assert not failures["rescore Arm 4 test_temporal_shift"]


def test_arm0_comparison_applies_the_tolerance_in_both_directions(tmp_path):
    fresh = tmp_path / "arm0"
    shutil.copytree(ARM0, fresh)
    assert all(r["within_tolerance"] for r in verify.compare_arm0(ARM0, fresh, 0.0))

    path = fresh / "regime_full.json"
    data = json.loads(path.read_text())
    data["test_in_distribution"]["policy_evaluation"]["primary_macro_f1"] += 0.01
    data["test_temporal_shift"]["policy_evaluation"]["full_micro_f1"] -= 0.01
    path.write_text(json.dumps(data))
    outside = [r for r in verify.compare_arm0(ARM0, fresh, 0.005) if not r["within_tolerance"]]
    assert {(r["regime"], r["split"], r["metric"]) for r in outside} == {
        ("full", "test_in_distribution", "primary_macro_f1"),
        ("full", "test_temporal_shift", "full_micro_f1"),
    }


def test_split_comparison_ignores_order_but_not_membership():
    a = {k: ["1", "2"] for k in verify.SPLIT_KEYS}
    assert verify.compare_splits(a, {k: ["2", "1"] for k in verify.SPLIT_KEYS}) == []
    assert verify.compare_splits(a, {**a, "val_ids": ["1", "3"]}) == ["val_ids: 2 ids differ"]
