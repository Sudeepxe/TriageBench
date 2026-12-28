"""Arm 4's platform-independent helpers. tests/test_lora_smoke.py covers the
parts that need MLX; everything here runs on any machine."""

import json

from triagebench.models.lora_arm import build_completion_examples, compute_iters, write_jsonl


def test_iterations_cover_three_passes_at_the_published_training_sizes():
    # Effective batch 16, 3 epochs; sizes from docs/RESULTS.md.
    assert compute_iters(985) == 61 * 3
    assert compute_iters(72_736) == 4546 * 3
    assert compute_iters(3) == 3  # never zero steps


def test_completion_examples_carry_the_text_and_the_label(tmp_path):
    rows = {"7": {"summary": "Toolbar übersized", "description": "Icons overlap", "component": "UI"}}
    examples = build_completion_examples(["7"], rows)
    assert examples[0]["completion"] == " UI"
    assert "Toolbar übersized" in examples[0]["prompt"]
    assert "Icons overlap" in examples[0]["prompt"]

    path = tmp_path / "nested" / "train.jsonl"
    write_jsonl(examples, path)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == examples
