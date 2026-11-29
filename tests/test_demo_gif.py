"""The demo GIF's text comes from the saved run (Pillow isn't needed for this)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_gif", ROOT / "scripts" / "demo_gif.py")
demo_gif = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo_gif)


def test_every_step_of_the_saved_run_is_shown():
    question, row, meta = demo_gif.read_run()
    texts = [text for text, _ in demo_gif.script(question, row)]
    assert texts[0] == f"Question: {question['question']}"
    for call in row["run"]["trace"]:
        (shown,) = [t for t in texts if call["tool"] in t]
        assert all(f"{k}={json.dumps(v)}" in shown for k, v in call["args"].items())
    assert any(t.startswith("Answer:") for t in texts)
    assert texts[-1].startswith("Expected: ")
    assert meta["model"] and meta["hardware"] and meta["model_revision"]


def test_failures_are_shown_as_they_are():
    question = {"question": "Q?", "answer": ["1"]}
    trace = [{"tool": "search_patients", "args": {}, "is_error": True, "count": 0}]
    row = {"answer": 0.0, "run": {"trace": trace, "answer_items": None}}
    texts = [text for text, _ in demo_gif.script(question, row)]
    assert "           -> error" in texts
    assert "Answer:   (no answer)" in texts
    assert "Expected: 1 (answer score 0)" in texts


@pytest.mark.parametrize(("count", "text"), [(0, "0 results"), (1, "1 result"), (3, "3 results")])
def test_result_counts(count, text):
    assert demo_gif.found(count) == text
