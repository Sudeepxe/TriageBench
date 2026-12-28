"""The demo's exported model must answer like the scikit-learn model it came from."""

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from triagebench.models.baseline import BaselineConfig, train_baseline

spec = importlib.util.spec_from_file_location("export_model", Path(__file__).parents[1] / "demo/export_model.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)

TEXTS = [
    "Toolbar icon overlaps\n\nThe toolbar icon overlaps the menu",
    "Menu icon missing\n\nThe menu shows no toolbar icon",
    "Breakpoint ignored\n\nDebug session skips the breakpoint",
    "Debug view frozen\n\nThe breakpoint suspends the debug view",
    "Table widget flickers\n\nNative widget table flickers on resize",
    "Widget resize wrong\n\nThe native table widget has the wrong size",
]
LABELS = ["UI", "UI", "Debug", "Debug", "SWT", "SWT"]


@pytest.fixture
def pipeline():
    return train_baseline(TEXTS, LABELS, BaselineConfig(C=10.0))


def test_exported_files_reproduce_the_sklearn_model(pipeline, tmp_path):
    export.export_model(pipeline, tmp_path, {"C": 10.0})
    texts = [*TEXTS, *export.TRICKY_TEXTS, "native toolbar breakpoint"]
    predictions, probabilities = export.score_exported(tmp_path, texts)
    np.testing.assert_allclose(probabilities, pipeline.predict_proba(texts), atol=1e-3)
    assert predictions[: len(TEXTS)] == LABELS


def test_model_file_records_classes_and_provenance(pipeline, tmp_path):
    export.export_model(pipeline, tmp_path, {"C": 10.0, "license": "CC-BY-SA-4.0"})
    model = json.loads((tmp_path / "model.json").read_text())
    n, classes = model["n_features"], len(model["classes"])
    assert model["classes"] == ["Debug", "SWT", "UI"]
    assert model["license"] == "CC-BY-SA-4.0"
    assert len(base64.b64decode((tmp_path / "weights.b64").read_text())) == 4 * n + 2 * n * classes


def test_samples_skip_long_and_personal_text():
    clean = {"summary": "Toolbar icon overlaps menu", "description": "The icon overlaps. " * 6, "component": "UI"}
    rows = {
        "1": clean,
        "2": {**clean, "description": clean["description"] + " mail me: someone@example.com"},
        "3": {**clean, "description": "x" * 5000},
    }
    record = {"ids": ["1", "2", "3"], "predictions": ["SWT", "UI", "UI"]}
    samples = export.pick_samples(rows, {"splits": {split: record for split in export.SPLITS}})
    assert [s["id"] for s in samples] == ["1", "1"]
    assert samples[0]["qlora_prediction"] == "SWT"
