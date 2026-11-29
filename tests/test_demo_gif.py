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
        (i,) = [i for i, t in enumerate(texts) if call["tool"] in t]
        assert all(f"{k}={json.dumps(v)}" in texts[i] for k, v in call["args"].items())
        assert texts[i + 1].endswith(f"-> {demo_gif.found(call['count'])}")
    assert texts[-2] == "Parsed answer: " + ", ".join(row["run"]["answer_items"])
    assert texts[-1] == f"Expected: {', '.join(question['answer'])} (answer score 1)"
    assert meta["model"] and meta["hardware"] and meta["model_revision"]


def lines_for(items, score=0.0, refused=False, failed=False, trace=()):
    question = {"question": "Q?", "answer": ["1"]}
    run = {"trace": list(trace), "answer_items": items, "refused": refused}
    return demo_gif.script(question, {"answer": score, "failed": failed, "run": run})


@pytest.mark.parametrize(
    ("items", "refused", "text"),
    [(["2"], False, "2"), (None, False, "(no answer)"), ([], True, "refused")],
    ids=["wrong", "missing", "refused"],
)
def test_wrong_answers_are_red(items, refused, text):
    lines = lines_for(items, refused=refused)
    assert lines[-2] == (f"Parsed answer: {text}", demo_gif.RED)
    assert lines[-1][0] == "Expected: 1 (answer score 0)"


def test_only_right_answers_are_green():
    assert lines_for(["1"], score=1.0)[-2] == ("Parsed answer: 1", demo_gif.GREEN)
    assert lines_for(["1"], score=1.0, failed=True)[-2][1] == demo_gif.RED


def test_tool_errors_are_shown():
    trace = [{"tool": "search_patients", "args": {}, "is_error": True, "count": 0}]
    assert "           -> error" in [text for text, _ in lines_for(None, trace=trace)]


def test_changed_questions_are_refused(tmp_path):
    meta = json.loads((demo_gif.DEMO / "demo_q001.json").read_text(encoding="utf-8"))
    meta["meta"]["questions_sha256"] = "0" * 16
    (tmp_path / "demo_q001.json").write_text(json.dumps(meta))
    rows = (demo_gif.DEMO / "demo_q001.jsonl").read_text(encoding="utf-8")
    (tmp_path / "demo_q001.jsonl").write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match="has changed since the run"):
        demo_gif.read_run(tmp_path)


@pytest.mark.parametrize(("count", "text"), [(0, "0 results"), (1, "1 result"), (3, "3 results")])
def test_result_counts(count, text):
    assert demo_gif.found(count) == text
