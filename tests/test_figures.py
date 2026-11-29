"""README figures: how wrong answers are grouped, and that the committed files are up to date."""

import asyncio
import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest
from mcp import Client

from fhir_agent_bench.figures import (
    CATEGORIES,
    END,
    MODELS,
    REASONS,
    START,
    THEMES,
    TOOLS,
    build_figures,
    findings,
    load,
    main,
    only_repeats,
    outcome,
)
from fhir_agent_bench.questions import Question
from fhir_agent_bench.report import RUNS, splice
from fhir_agent_bench.server import create_server
from fhir_agent_bench.store import BundleStore

ROOT = Path(__file__).resolve().parents[1]
NAMES = Question("q1", "filtered", "?", [], "set", ["Gingivitis", "Injury of neck"])
REFUSE = Question("q2", "refusal", "?", [], "refuse")


def _row(items=(), answer=0.0, refused=False, format_ok=True, failed=False, finish=("stop",)):
    run = {
        "answer_items": list(items),
        "refused": refused,
        "format_ok": format_ok,
        "finish_reasons": list(finish),
    }
    return {"answer": answer, "failed": failed, "run": run}


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (["Gingivitis (disorder)", "Injury of neck", "Gingivitis (disorder)"], True),
        (["Gingivitis - 2020-01-01", "Injury of neck", "Gingivitis - 2023-01-01"], True),
        (["Gingivitis", "Gingivitis"], False),  # one is missing
        (["Gingivitis", "Injury of neck", "Stress"], False),  # an extra name
        (["Gingivitis", "Injury of neck", "Gingivitis", "Stress"], False),
        (["Gingivitis", "Stress", "Stress"], False),
        (["Gingivitis", "Injury of neck"], False),  # already right
        ([], False),
    ],
)
def test_only_repeats(items, expected):
    assert only_repeats(NAMES, items) is expected


def test_repeated_values_in_an_ordered_answer_are_not_names():
    question = Question("q3", "lookup", "?", [], "ordered", ["6.1"])
    assert not only_repeats(question, ["6.1", "6.1"])


@pytest.mark.parametrize(
    ("question", "row", "expected"),
    [
        (NAMES, _row(answer=1.0), "right"),
        (NAMES, _row(answer=1.0, failed=True), "failed"),
        (NAMES, _row(format_ok=False, finish=["tool_calls", "length"]), "cut_off"),
        # an earlier reply was cut off, but not the final one
        (NAMES, _row(format_ok=False, finish=["length", "stop"]), "format"),
        (NAMES, _row(refused=True), "refusal"),
        (REFUSE, _row(), "refusal"),
        (REFUSE, _row(refused=True), "other"),  # refused, but read data first
        (REFUSE, _row(refused=True, format_ok=False), "format"),
        (NAMES, _row(["Gingivitis", "Gingivitis", "Injury of neck"]), "repeats"),
        (NAMES, _row(["Stress"]), "other"),
    ],
)
def test_outcome_is_the_first_reason_that_applies(question, row, expected):
    assert outcome(question, row) == expected


def test_reasons_letters_and_models():
    letters = [letter for _, letter, _ in REASONS]
    assert len(set(letters)) == len(letters)
    assert set(MODELS) == {name for _, name, _ in RUNS}
    assert all(len(theme["models"]) == len(MODELS) for theme in THEMES.values())


def test_every_tool_of_the_server_is_counted():
    async def names():
        async with Client(create_server(BundleStore.fixture())) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    assert sorted(TOOLS) == sorted(asyncio.run(names()))


def test_outcomes_agree_with_the_saved_scores():
    questions, runs = load(ROOT)
    assert runs and {q.category for q in questions.values()} == set(CATEGORIES)
    for run in runs:
        count, s = Counter(run["outcomes"].values()), run["summary"]
        assert sum(count.values()) == s["n"]
        assert count["right"] == round(s["answer"] * s["n"])
        assert count["cut_off"] + count["format"] == s["format_failures"]
        assert count["failed"] == s["run_errors"]
        for category, info in s["by_category"].items():
            ids = [q.id for q in questions.values() if q.category == category]
            right = sum(run["outcomes"][i] == "right" for i in ids)
            assert (right, len(ids)) == (round(info["answer"] * info["n"]), info["n"])


def _copy(tmp_path):
    for folder in ("results", "questions"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("._*"))
    shutil.copy(ROOT / "README.md", tmp_path / "README.md")
    return tmp_path


def test_nothing_is_drawn_if_the_questions_have_changed(tmp_path):
    root = _copy(tmp_path)
    path = root / "questions" / "synthea.jsonl"
    path.write_text(path.read_text("utf-8") + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="questions have changed"):
        build_figures(root)


def _edit_rows(root, edit):
    path = root / "results" / f"{MODELS[0]}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    edit(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_rows_must_match_the_questions(tmp_path):
    root = _copy(tmp_path)
    _edit_rows(root, lambda rows: rows.reverse())
    with pytest.raises(ValueError, match="don't match its questions"):
        build_figures(root)


def test_rows_must_add_up_to_the_saved_scores(tmp_path):
    root = _copy(tmp_path)
    _edit_rows(root, lambda rows: rows[0].update(answer=1 - rows[0]["answer"]))
    with pytest.raises(ValueError, match="don't add up to its answer score"):
        build_figures(root)


def test_runs_must_use_the_data_in_the_load_record(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / "synthea_load.json"
    record = json.loads(path.read_text("utf-8")) | {"bundles_sha256": "other"}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="other data"):
        build_figures(root)


def test_figures_have_the_scores_set_ups_and_valid_xml():
    _, runs = load(ROOT)
    figures = build_figures(ROOT)
    assert {name.rsplit("-", 1)[1] for name in figures} == {f"{t}.svg" for t in THEMES}
    for text in figures.values():
        ET.fromstring(text)
    for theme in THEMES:
        svg = figures[f"scores-{theme}.svg"]
        for run in runs:
            assert f">{run['summary']['answer']:.3f}</text>" in svg
        for name in ("scores", "question-map", "wrong-answers"):
            text = figures[f"{name}-{theme}.svg"]
            assert all(r["meta"]["hardware"] in text for r in runs)
            assert f"{len(runs[0]['outcomes'])} questions" in text


def test_different_set_ups_and_unknown_hardware_are_named(tmp_path):
    root = _copy(tmp_path)
    assert "can't be put down to the models alone" in findings(root)
    assert "hardware and precision are unknown" in build_figures(root)["scores-light.svg"]
    # with only one set-up, there's nothing to warn about
    (root / "results" / f"{MODELS[0]}.json").unlink()
    text = findings(root)
    assert "models alone" not in text and "Each model ran once" in text


def test_the_map_has_one_square_per_question_and_model():
    questions, runs = load(ROOT)
    svg = build_figures(ROOT)["question-map-light.svg"]
    assert len(re.findall(r'width="26" height="26"', svg)) == len(questions) * len(runs)


def test_main_writes_the_figures_and_findings(tmp_path):
    root = _copy(tmp_path)
    main(["--root", str(root)])
    written = {p.name: p.read_text("utf-8") for p in (root / "docs" / "figures").iterdir()}
    assert {k: v for k, v in written.items() if not k.startswith("._")} == build_figures(root)
    assert findings(root) in (root / "README.md").read_text("utf-8")


def test_the_repo_figures_and_findings_are_up_to_date():
    figures = build_figures(ROOT)
    folder = ROOT / "docs" / "figures"
    assert {p.name for p in folder.glob("[!.]*.svg")} == set(figures), "run fab-figures"
    for name, svg in figures.items():
        assert (folder / name).read_text(encoding="utf-8") == svg, f"{name}: run fab-figures"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert splice(readme, findings(ROOT), START, END) == readme, "run fab-figures"


def test_every_figure_in_the_readme_exists_in_both_themes():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    used = re.findall(r'(?:src|srcset)="(docs/figures/[^"]+)"', readme)
    assert set(used) == {f"docs/figures/{name}" for name in build_figures(ROOT)}
    assert all((ROOT / path).exists() for path in used)
