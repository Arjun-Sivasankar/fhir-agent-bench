"""README figures: how wrong answers are grouped, and that the committed files are up to date."""

import asyncio
import copy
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
    EXAMPLE_RUN,
    MODELS,
    REASONS,
    SCORING_ID,
    START,
    STEPS_ID,
    THEMES,
    TOOLS,
    Svg,
    W,
    build_figures,
    example,
    findings,
    load,
    main,
    only_repeats,
    outcome,
    records,
    scores,
    wrong_answers,
)
from fhir_agent_bench.questions import Question
from fhir_agent_bench.report import RUNS, splice
from fhir_agent_bench.server import create_server
from fhir_agent_bench.store import BundleStore

ROOT = Path(__file__).resolve().parents[1]
NAMES = Question("q1", "filtered", "?", [], "set", ["Gingivitis", "Injury of neck"])
REFUSE = Question("q2", "refusal", "?", [], "refuse")


def _row(
    items=(),
    answer=0.0,
    refused=False,
    format_ok=True,
    failed=False,
    finish=("stop",),
    hit_step_limit=False,
):
    run = {
        "hit_step_limit": hit_step_limit,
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
        # the scoring allows extra words, but these aren't repeats
        (["Gingivitis", "Injury of neck", "No gingivitis"], False),
        (["Gingivitis", "Injury of neck", "Chronic gingivitis"], False),
        (["Gingivitis", "Injury of neck", "Old injury of neck and back"], False),
    ],
)
def test_only_repeats(items, expected):
    assert only_repeats(NAMES, items) is expected


@pytest.mark.parametrize(
    ("gold", "items", "expected"),
    [
        (["metformin"], ["Metformin 500 MG Oral Tablet", "metformin 850 MG"], True),
        (["metformin"], ["Metformin 500 MG Oral Tablet", "insulin"], False),
        (["Stress"], ["Stress (finding)", "Stress fracture"], False),
        (["Anemia"], ["Anemia", "Iron deficiency anemia"], False),
        (["Gingivitis"], ["Gingivitis (disorder) – 2020-01-01", "gingivitis (2023-01-01)"], True),
    ],
)
def test_only_dates_tags_doses_and_forms_are_ignored(gold, items, expected):
    assert only_repeats(Question("q4", "lookup", "?", [], "set", gold), items) is expected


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
        (
            NAMES,
            _row(format_ok=False, finish=["tool_calls"], hit_step_limit=True),
            "step_limit",
        ),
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
        no_answer = count["step_limit"] + count["cut_off"] + count["format"]
        assert no_answer == s["format_failures"]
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


def _edit_rows(root, edit, name=MODELS[0]):
    path = root / "results" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    edit(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_rows_must_match_the_questions(tmp_path):
    root = _copy(tmp_path)
    _edit_rows(root, lambda rows: rows.reverse())
    with pytest.raises(ValueError, match="don't match its questions"):
        build_figures(root)


def _edit_summary(root, name, **changes):
    path = root / "results" / f"{name}.json"
    data = json.loads(path.read_text("utf-8"))
    data["summary"] |= changes
    path.write_text(json.dumps(data), encoding="utf-8")


def test_every_row_must_get_its_saved_scores_again(tmp_path):
    root = _copy(tmp_path)

    def swap(rows):  # the average stays the same
        a, b = (next(r for r in rows if r["id"] == i) for i in (STEPS_ID, "q945"))
        a["answer"], b["answer"] = b["answer"], a["answer"]

    _edit_rows(root, swap, EXAMPLE_RUN)
    with pytest.raises(ValueError, match=f"{STEPS_ID} doesn't get its saved scores"):
        build_figures(root)


@pytest.mark.parametrize("key", ["missed_refusals", "false_refusals", "answer", "cut_off"])
def test_rows_must_add_up_to_every_saved_total(tmp_path, key):
    root = _copy(tmp_path)
    _edit_summary(root, MODELS[0], **{key: 3})
    with pytest.raises(ValueError, match="don't add up to its saved totals"):
        findings(root)


def test_unusual_line_breaks_in_a_reply_are_read(tmp_path):
    root = _copy(tmp_path)
    path = root / "results" / f"{MODELS[0]}.jsonl"
    rows = [json.loads(line) for line in path.read_text("utf-8").split("\n") if line]
    rows[0]["run"]["answer"] += "\u2028"
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    assert len(load(root)[1]) == len(load(ROOT)[1])


def _scores(*values):
    return dict(zip(("tool_selection", "args", "answer", "refusal_correct"), values, strict=True))


def test_the_examples_must_show_what_the_readme_says():
    questions, runs = load(ROOT)
    run = example(questions, runs)
    rows = run["rows"]
    changed = {**run, "rows": {**rows, STEPS_ID: {**rows[STEPS_ID], **_scores(1, 1, 0, 1)}}}
    with pytest.raises(ValueError, match="no longer shows the steps"):
        example(questions, [changed])
    reply = copy.deepcopy(rows[STEPS_ID])
    reply["run"]["calls"][-1]["args"]["limit"] = 10
    with pytest.raises(ValueError, match="no longer shows the steps"):
        example(questions, [{**run, "rows": {**rows, STEPS_ID: reply}}])
    changed = {**run, "rows": {**rows, SCORING_ID: {**rows[SCORING_ID], **_scores(0, 1, 0, 1)}}}
    with pytest.raises(ValueError, match="only repeated names"):
        example(questions, [changed])
    changed = {**run, "outcomes": {**run["outcomes"], SCORING_ID: "other"}}
    with pytest.raises(ValueError, match="only repeated names"):
        example(questions, [changed])
    with pytest.raises(ValueError, match="need a finished"):
        example(questions, [])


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


def _bars(svg, fill):
    """The widths of the bars in one colour (without their 4 px round ends)."""
    found = re.findall(rf'<path d="M[\d.]+ [\d.]+h([\d.]+)q[^"]*" fill="{fill}"/>', svg)
    return [float(w) + 4 for w in found]


def test_bars_match_their_values():
    questions, runs = load(ROOT)
    svg = str(scores("light", questions, runs))
    for run in runs:
        colour = THEMES["light"]["models"][MODELS.index(run["name"])]
        values = [run["summary"][m] for m in _scores(1, 1, 1, 1)]
        assert _bars(svg, colour) == pytest.approx([530 * v for v in values if v], abs=0.1)
    svg = str(wrong_answers("light", runs))
    count = [Counter(run["outcomes"].values()) for run in runs]
    most = max(c[key] for c in count for key, _, _ in REASONS)
    for run, c in zip(runs, count, strict=True):
        colour = THEMES["light"]["models"][MODELS.index(run["name"])]
        expected = [460 * c[key] / most for key, _, _ in REASONS if c[key]]
        assert _bars(svg, colour) == pytest.approx(expected, abs=0.1)
    record = json.loads((ROOT / "results" / "synthea_load.json").read_text("utf-8"))
    widths = _bars(str(records("light", record)), THEMES["light"]["accent"])
    created = record["created"]
    expected = [500 * created[k] / created["Observation"] for k in ("Observation", "Condition")]
    assert [widths[0], widths[2]] == pytest.approx(expected, abs=0.1)


def test_the_never_refusing_line_is_at_the_right_score():
    questions, runs = load(ROOT)
    svg = str(scores("light", questions, runs))
    never = sum(q.answer_kind != "refuse" for q in questions.values()) / len(questions)
    x = re.search(rf'<line x1="([\d.]+)"[^>]*stroke="{THEMES["light"]["ink"]}"', svg)[1]
    assert float(x) == pytest.approx(220 + 530 * never, abs=0.1)
    assert svg.index(f"never refusing: {never:.2f}") < svg.rindex('paint-order="stroke"')


def test_findings_give_missed_and_wrong_refusals_in_order():
    _, runs = load(ROOT)
    for run in runs:
        s = run["summary"]
        text = f"{s['missed_refusals']} missed and {s['false_refusals']} wrong refusals"
        assert f"{run['label']}: {s['refusal_correct']:.3f}, with {text}" in findings(ROOT)


def test_ticks_and_crosses_follow_the_scores():
    figures = build_figures(ROOT)
    good, bad = (f'r="10" fill="{THEMES["light"][k]}"' for k in ("good", "bad"))
    assert (figures["one-question-light.svg"].count(good)) == 4
    assert bad not in figures["one-question-light.svg"]
    marks = re.findall(
        rf'r="10" fill="({THEMES["light"]["good"]}|{THEMES["light"]["bad"]})"',
        figures["scoring-light.svg"],
    )
    assert marks == [THEMES["light"][k] for k in ("good", "good", "bad", "good")]


def test_text_is_escaped():
    svg = Svg("light", 10, 'a "label" <b>')
    svg.text(0, 0, "x < y & z")
    svg.value(0, 0, "<i>")
    assert "x &lt; y &amp; z" in str(svg) and "&lt;i&gt;" in str(svg)
    ET.fromstring(str(svg))


def _four_models():
    """Both real runs, copied so that all four planned models have one."""
    questions, runs = load(ROOT)
    labels = {name: label for label, name, _ in RUNS}
    four = [
        {**copy.deepcopy(runs[i % len(runs)]), "name": name, "label": labels[name]}
        for i, name in enumerate(MODELS)
    ]
    return questions, four


def test_models_are_always_drawn_in_the_same_order(monkeypatch):
    from fhir_agent_bench import figures

    _, runs = load(ROOT)
    load_runs = figures.load_runs
    monkeypatch.setattr(figures, "load_runs", lambda path: load_runs(path)[::-1])
    again = [r["name"] for r in load(ROOT)[1]]
    assert again == [r["name"] for r in runs] == sorted(again, key=MODELS.index)


def test_four_models_fit():
    questions, runs = _four_models()
    for svg in (scores("light", questions, runs), wrong_answers("light", runs)):
        text = str(svg)
        legend = [
            (float(x), float(y))
            for x, y in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)" width="12" height="12"', text)
        ]
        subtitle = re.findall(r'<text x="24" y="([\d.]+)" font-size="14"', text)
        first_grid_line = float(re.search(r'<line x1="[\d.]+" y1="([\d.]+)"', text)[1])
        assert len(legend) == 4
        # the subtitle, the legend and the graph are below each other
        assert max(map(float, subtitle)) < min(y for _, y in legend)
        assert max(y for _, y in legend) + 12 < first_grid_line
        for (x, _), run in zip(legend, runs, strict=True):
            assert x + 18 + 7.2 * len(run["label"]) <= W - 24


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
