"""Results tables and page, built from small result files."""

import json
import re

import pytest

from fhir_agent_bench.report import (
    END,
    NO_RESULTS,
    RUNS,
    SHARED,
    START,
    build,
    build_page,
    load_runs,
    main,
)

NAMES = [name for _, name in RUNS]
BOTH_MARKERS = f"a\n{START}\nPREVIOUS\n{END}\nb\n"


def _write(folder, name, i, **meta):
    scores = {"tool_selection": 0.9, "args": 0.8, "answer": i / 10, "refusal_correct": 0.75}
    summary = {
        "n": 3,
        **scores,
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
        "model": f"model-{i}",
        "model_revision": f"rev{i}",
        "backend": "mlx",
        "hardware": "Mac <M4>",
        "questions_sha256": "q",
        "question_ids": ["a", "b", "c"],
        "data": "http://127.0.0.1:8080/fhir",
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
    assert "**Hardware: Mac <M4>**" in text
    first, second = RUNS[0][0], RUNS[1][0]
    assert f"| {first} | 0.900 | 0.800 | 0.100 | 0.750 | 1 | 2 | 1 | 2.5 | 4.2 / 9.9 |" in text
    assert f"| {second} | 0.900 | 0.800 | 0.200 | 0.750 | 1 | 2 | 2 | 2.5 | 4.2 / 9.9 |" in text
    assert "| Model | lookup (n=2) | multi step (n=1) |" in text
    assert f"| {second} | 0.500 | 0.800 |" in text
    assert f"{second}: `model-2` at `rev2` (mlx)" in text
    assert RUNS[2][0] not in text  # its run doesn't exist


@pytest.mark.parametrize("key", SHARED)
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


def test_each_machine_gets_its_own_tables(results):
    _write(results, NAMES[2], 3, hardware="RTX 5060")
    _, mac, laptop = build(results).split("**Hardware: ")
    assert "model-1" in mac and "model-2" in mac and "model-3" not in mac
    assert laptop.startswith("RTX 5060**") and "model-3" in laptop and "model-1" not in laptop
    assert build_page(results).count("<h2>Results: ") == 2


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
