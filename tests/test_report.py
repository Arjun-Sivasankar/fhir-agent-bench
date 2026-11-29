"""Results tables and page, built from small result files."""

import html
import json
import re

import pytest

from fhir_agent_bench.report import (
    COMPARISON_NOTE,
    END,
    NO_RESULTS,
    RUNS,
    SETUP,
    SHARED,
    START,
    build,
    build_page,
    load_runs,
    main,
)

NAMES = [name for _, name, _ in RUNS]
MODELS = dict((name, model) for _, name, model in RUNS)
BOTH_MARKERS = f"a\n{START}\nPREVIOUS\n{END}\nb\n"


def _write(folder, name, i, **meta):
    scores = {"tool_selection": 0.9, "args": 0.8, "answer": i / 10, "refusal_correct": 0.75}
    summary = {
        "n": 3,
        "n_completed": 3 - i % 2,
        **scores,
        "missed_refusals": 4,
        "false_refusals": 5,
        "format_failures": 1,
        "cut_off": 2,
        "run_errors": i,
        "steps_mean": 2.5,
        "latency_ms": {"p50": 4200.0, "p95": 9900.0},
        "by_category": {
            "lookup": {"n": 2, **scores, "answer": 0.5},
            "multi_step": {"n": 1, **scores, "answer": 1.0 - i / 10},
        },
    }
    base = {
        "model": MODELS[name],
        "model_revision": f"rev{i}",
        "backend": "mlx",
        "hardware": "Mac <M4>",
        "questions_sha256": "q",
        "question_ids": ["a", "b", "c"],
        "limit": 0,
        "finished_utc": "2026-11-29T12:00:00+00:00",
        "data": "http://127.0.0.1:8080/fhir",
        "bundles_sha256": "0123456789abcdef0123",
        "temperature": 0.0,
        "max_steps": 8,
        "max_tokens": 1024,
        "stop": ["<|endoftext|>"],
        "thinking_disabled": True,
        "system_prompt_sha256": "p",
        "fhir_agent_bench": "0.3.0",
    }
    data = {"meta": {**base, **meta}, "summary": summary}
    (folder / f"{name}.json").write_text(json.dumps(data))


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "results"
    folder.mkdir()
    _write(folder, NAMES[0], 1)
    _write(folder, NAMES[1], 2)
    return folder


def test_tables_use_each_runs_own_numbers(results):
    text = build(results)
    assert "**Hardware and software: Mac <M4>; mlx**" in text
    first, second = RUNS[0][0], RUNS[1][0]
    end = "2.5 | 4.2 / 9.9 |"
    assert f"| {first} | 0.900 | 0.800 | 0.100 | 0.750 | 4 | 5 | 1 | 2 | 1 | {end}" in text
    assert f"| {second} | 0.900 | 0.800 | 0.200 | 0.750 | 4 | 5 | 1 | 2 | 2 | {end}" in text
    assert "| Model | lookup (n=2) | multi step (n=1) |" in text
    assert f"| {second} | 0.500 | 0.800 |" in text
    assert f"{second}: `{RUNS[1][2]}` at `rev2`" in text and "`0123456789abcdef`" in text
    note = f"No finished result yet: {RUNS[2][0]}; {RUNS[3][0]}."
    assert note in text and note in build_page(results)


def test_how_wrong_formats_count_is_explained(results):
    for text in (
        "counts as no answer and as not refusing, even if it says it refuses",
        "a refusal in the wrong format counts as a right decision",
    ):
        assert text in build(results) and text in build_page(results)


def test_how_repeated_names_count_is_explained(results):
    text = "an answer that repeats a name counts as wrong"
    assert text in build(results) and text in build_page(results)


def test_unusual_names_and_stop_strings_keep_the_layout(results):
    _write(results, NAMES[3], 4, **{**API, "hardware": "hosted | API"}, stop=["\n\n"])
    text = build(results)
    assert f"| {RUNS[3][0]} | hosted \\| API; Some API | 0.900 |" in text
    assert "extra stop strings: `\\n\\n`." in text


def test_missed_and_wrong_refusals_have_their_own_columns(results):
    head = next(line for line in build(results).splitlines() if line.startswith("| Model | Right"))
    columns = [c.strip() for c in head.strip("|").split("|")]
    assert columns[4:7] == ["Right refusal decision", "Missed refusals", "Wrong refusals"]


def test_no_note_when_every_model_has_a_result(results):
    _write(results, NAMES[2], 3)
    _write(results, NAMES[3], 4)
    assert "No finished result yet" not in build(results) + build_page(results)


def test_a_run_where_everything_failed_has_no_latency(results):
    path = results / f"{NAMES[0]}.json"
    data = json.loads(path.read_text())
    data["summary"] |= {"n_completed": 0, "steps_mean": None}
    data["summary"]["latency_ms"] = {"p50": float("nan"), "p95": float("nan")}
    path.write_text(json.dumps(data))
    assert "| - | - |" in build(results) and "nan" not in build(results)
    build_page(results)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"model": "mlx-community/Qwen3-1.7B-4bit"}, "ran mlx-community/Qwen3-1.7B-4bit, not"),
        ({"limit": 3}, "only some of the questions"),
        ({"finished_utc": None}, "hasn't finished"),
    ],
)
def test_wrong_model_and_partial_runs_are_refused(results, changes, message):
    _write(results, NAMES[1], 2, **changes)
    with pytest.raises(ValueError, match=message):
        load_runs(results)


def test_runs_must_say_which_data_they_used(results):
    for i, name in enumerate(NAMES[:2], 1):
        _write(results, name, i, bundles_sha256="")
    with pytest.raises(ValueError, match="which data it used"):
        load_runs(results)


@pytest.mark.parametrize("key", SHARED + SETUP)
def test_runs_with_other_settings_are_refused(results, key):
    other = ["x", "y", "z"] if key == "question_ids" else "other"
    _write(results, NAMES[1], 2, **{key: other})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        load_runs(results)


def test_a_setting_missing_from_every_run_is_refused(results):
    for name in NAMES[:2]:
        data = json.loads((results / f"{name}.json").read_text())
        del data["meta"]["max_tokens"]
        (results / f"{name}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differ in max_tokens"):
        load_runs(results)


def test_unfinished_run_is_refused(results):
    path = results / f"{NAMES[0]}.json"
    data = json.loads(path.read_text())
    data["summary"]["n"] = 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hasn't finished"):
        load_runs(results)


@pytest.mark.parametrize("other", [{"hardware": "RTX 5060"}, {"backend": "vllm 0.9"}])
def test_each_machine_and_server_gets_its_own_tables(results, other):
    _write(results, NAMES[2], 3, **other)
    _, mac, second = build(results).split("**Hardware and software: ")
    assert RUNS[0][2] in mac and RUNS[1][2] in mac and RUNS[2][2] not in mac
    assert RUNS[2][2] in second and RUNS[0][2] not in second
    assert build_page(results).count("<h2>Results: ") == 2


API = {
    "hardware": "hosted API",
    "backend": "Some API",
    "model_revision": "",
    "provider": "some-api",
}


@pytest.mark.parametrize("key", SHARED)
def test_another_set_up_still_needs_the_same_questions_data_and_limits(results, key):
    other = ["x", "y", "z"] if key == "question_ids" else "other"
    _write(results, NAMES[3], 4, **{**API, key: other})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        load_runs(results)


@pytest.mark.parametrize("key", SETUP)
def test_every_set_up_must_give_its_own_settings(results, key):
    _write(results, NAMES[3], 4, **API)
    path = results / f"{NAMES[3]}.json"
    data = json.loads(path.read_text())
    del data["meta"][key]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"differ in {key}"):
        load_runs(results)


def test_models_on_different_set_ups_are_compared_without_latency(results):
    _write(results, NAMES[3], 4, **API, stop=[], thinking_disabled=False)
    text, page = build(results), build_page(results)
    table, mac, api = text.split("**Hardware and software: ")
    assert table.startswith("**All models**")
    assert (
        "| Model | Hardware and software | Right tools | Right arguments | Right answer "
        "| Right refusal decision | Missed refusals | Wrong refusals | Bad final answer format "
        "| Cut off | Failed runs |\n"
    ) in table
    scores = "0.900 | 0.800 | 0.100 | 0.750 | 4 | 5 | 1 | 2 | 1 |\n"
    assert f"| {RUNS[0][0]} | Mac <M4>; mlx | {scores}" in table
    scores = "0.900 | 0.800 | 0.400 | 0.750 | 4 | 5 | 1 | 2 | 4 |\n"
    assert f"| {RUNS[3][0]} | hosted API; Some API | {scores}" in table
    assert "4.2 / 9.9" not in table and COMPARISON_NOTE in table
    assert html.escape(COMPARISON_NOTE) in page and "<td>Mac &lt;M4&gt;; mlx</td>" in page
    for text_ in ("Whether the model was thinking wasn't recorded", "This is a hosted API"):
        assert text_ in api and text_ not in mac and html.escape(text_) in page
    assert "thinking off; extra stop strings: `<|endoftext|>`." in mac
    assert "thinking left at the default; extra stop strings: none." in api
    version = "(exact version unknown; run finished on 2026-11-29)"
    assert f"{RUNS[3][0]}: `{RUNS[3][2]}` {version}" in api
    assert "<h2>All models</h2>" in page and "<td>hosted API; Some API</td>" in page


def test_one_set_up_needs_no_comparison(results):
    assert "All models" not in build(results) + build_page(results)


def test_page_has_the_same_numbers_and_escapes_text(results):
    page = build_page(results)
    assert "Mac &lt;M4&gt;" in page and "<M4>" not in page
    cells = re.findall(r"<td>(.*?)</td>", page)
    assert cells[:4] == [RUNS[0][0], "0.900", "0.800", "0.100"]
    assert page.count("<svg") == 3  # overall and two categories
    assert 'width="54.0"' in page  # 0.1 of the 540 px plot


def test_readme_block_is_replaced(results, tmp_path):
    readme, page = tmp_path / "README.md", tmp_path / "site" / "index.html"
    readme.write_text(BOTH_MARKERS)
    main(["--results-dir", str(results), "--readme", str(readme), "--page", str(page)])
    text = readme.read_text()
    assert text.startswith(f"a\n{START}\n**Hardware") and text.endswith(f"\n{END}\nb\n")
    assert "PREVIOUS" not in text and page.exists()


def test_missing_markers_leave_the_readme_alone(results, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers")
    with pytest.raises(ValueError, match="markers"):
        main(["--results-dir", str(results), "--readme", str(readme)])
    assert readme.read_text() == "no markers"


def test_without_any_runs(tmp_path):
    assert build(tmp_path) == NO_RESULTS + "\n"
    assert NO_RESULTS in build_page(tmp_path)


def test_the_repo_readme_is_up_to_date():
    from pathlib import Path

    from fhir_agent_bench.report import splice

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert splice(readme, build(root / "results")) == readme, "run fab-report --readme README.md"
