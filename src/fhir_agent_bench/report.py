"""Results tables for the README and the results page: `fab-report`.

Every number comes from `results/*.json` (standard library only). Runs that used other questions,
data, prompts or limits can't be in the same report. Each hardware and software set-up gets its own
tables. With more than one set-up, a table before them compares the scores and names each set-up.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

REPO_URL = "https://github.com/Arjun-Sivasankar/fhir-agent-bench"
# (label, name of its `fab-run` run, model ID). Models without a finished run are named.
RUNS = [
    ("Qwen3-1.7B, 4-bit", "synthea_qwen3-1.7b-4bit", "mlx-community/Qwen3-1.7B-4bit"),
    ("Qwen3-4B, 4-bit", "synthea_qwen3-4b-4bit", "mlx-community/Qwen3-4B-4bit"),
    ("Qwen3-8B, 4-bit", "synthea_qwen3-8b-4bit", "mlx-community/Qwen3-8B-4bit"),
    (
        "deepseek-v4.1-flash (via OpenCode Go API)",
        "synthea_deepseek-v4.1-flash",
        "deepseek-v4.1-flash",
    ),
]
METRICS = (
    ("tool_selection", "Right tools"),
    ("args", "Right arguments"),
    ("answer", "Right answer"),
    ("refusal_correct", "Right refusal decision"),
)
# Must be the same in every run.
SHARED = (
    "questions_sha256",
    "question_ids",
    "data",
    "bundles_sha256",
    "temperature",
    "max_steps",
    "max_tokens",
    "system_prompt_sha256",
    "fhir_agent_bench",
)
# These depend on how a model is served, so they only have to match within one set-up. The notes
# under each set-up's tables give them.
SETUP = ("stop", "thinking_disabled")
START, END = "<!-- results:start -->", "<!-- results:end -->"
NO_RESULTS = "No model runs have finished yet."

CSS = """
:root{--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--grid:#e4e3df;--mark:#2a78d6;
--font:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
@media (prefers-color-scheme:dark){:root{--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
--grid:#383835;--mark:#3987e5}}
body{margin:0;background:var(--surface);color:var(--ink);font:16px/1.5 var(--font)}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px}
h3{font-size:16px;margin:24px 0 4px}.muted{color:var(--ink2);font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:6px 8px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:600}
svg text{fill:var(--ink2);font:12px var(--font)}svg .label{fill:var(--ink)}
svg .grid{stroke:var(--grid)}svg .bar{fill:var(--mark)}a{color:var(--mark)}
"""


def load_runs(results_dir: Path) -> list[dict]:
    """The finished runs, after checking that they're complete and can be compared."""
    runs = []
    for label, name, model in RUNS:
        path = results_dir / f"{name}.json"
        if path.exists():
            run = {"label": label, "name": name, **json.loads(path.read_text("utf-8"))}
            if run["meta"]["model"] != model:
                raise ValueError(f"{name} ran {run['meta']['model']}, not {model}")
            runs.append(run)
    for run in runs:
        meta = run["meta"]
        for key in SHARED:
            if key not in meta or meta[key] != runs[0]["meta"].get(key):
                raise ValueError(f"{run['name']} and {runs[0]['name']} differ in {key}")
        if not meta["bundles_sha256"]:
            raise ValueError(f"{run['name']} doesn't say which data it used (--load-record)")
        if meta.get("limit") != 0:
            raise ValueError(f"{run['name']} covers only some of the questions (--limit)")
        if not meta.get("finished_utc") or run["summary"]["n"] != len(meta["question_ids"]):
            raise ValueError(f"{run['name']} hasn't finished")
    for group in by_setup(runs).values():
        for run in group:
            for key in SETUP:
                if key not in run["meta"] or run["meta"][key] != group[0]["meta"].get(key):
                    raise ValueError(f"{run['name']} and {group[0]['name']} differ in {key}")
    return runs


def missing(runs: list[dict]) -> list[str]:
    names = {r["name"] for r in runs}
    return [label for label, name, _ in RUNS if name not in names]


def missing_note(runs: list[dict]) -> str:
    labels = missing(runs)
    return f"No finished result yet: {'; '.join(labels)}." if labels else ""


def by_setup(runs: list[dict]) -> dict[str, list[dict]]:
    """Runs grouped by hardware and serving software, including its version."""
    groups: dict[str, list[dict]] = {}
    for run in runs:
        setup = f"{run['meta']['hardware']}; {run['meta']['backend']}"
        groups.setdefault(setup, []).append(run)
    return groups


def main_rows(runs: list[dict]) -> list[list[str]]:
    head = ["Model", *(title for _, title in METRICS), "Missed refusals", "Wrong refusals"]
    head += ["Bad final answer format", "Cut off", "Failed runs"]
    head += ["Model calls (mean)", "Latency p50 / p95 (s)"]
    rows = [head]
    for run in runs:
        s = run["summary"]
        lat, done = s["latency_ms"], s["n_completed"]
        rows.append(
            [
                run["label"],
                *(f"{s[metric]:.3f}" for metric, _ in METRICS),
                str(s["missed_refusals"]),
                str(s["false_refusals"]),
                str(s["format_failures"]),
                str(s["cut_off"]),
                str(s["run_errors"]),
                f"{s['steps_mean']:.1f}" if done else "-",
                f"{lat['p50'] / 1000:.1f} / {lat['p95'] / 1000:.1f}" if done else "-",
            ]
        )
    return rows


def comparison_rows(runs: list[dict]) -> list[list[str]]:
    """The scores of all models, each with its set-up. Latency stays in the set-up's own table."""
    rows = []
    for setup, group in by_setup(runs).items():
        head, *body = main_rows(group)
        rows = rows or [[head[0], "Hardware and software", *head[1:-2]]]
        # without the last two columns: model calls and latency
        rows += [[row[0], setup, *row[1:-2]] for row in body]
    return rows


COMPARISON_NOTE = (
    "The questions, data checksum, prompt, requested temperature and limits are the same for "
    "every model. The hardware and software aren't, and the thinking setting and stop strings can "
    "differ too (see the notes under each set-up's tables). So the score differences can't be put "
    "down to the models alone. Each model ran once, so small differences may not mean much. "
    "Latency isn't compared, because it depends on the hardware and, for an API, on the network "
    "and how busy the service is."
)


def category_rows(runs: list[dict]) -> list[list[str]]:
    """Share of right answers per question category."""
    categories = runs[0]["summary"]["by_category"]
    rows = [["Model", *(f"{c.replace('_', ' ')} (n={v['n']})" for c, v in categories.items())]]
    for run in runs:
        scores = run["summary"]["by_category"]
        rows.append([run["label"], *(f"{scores[c]['answer']:.3f}" for c in categories)])
    return rows


def notes(runs: list[dict]) -> list[str]:
    """What the numbers cover and how they were measured."""
    m = runs[0]["meta"]
    models = "; ".join(
        f"{r['label']}: `{r['meta']['model']}`"
        + (
            f" at `{rev}`"
            if (rev := r["meta"]["model_revision"])
            else f" (exact version unknown; run finished on {r['meta']['finished_utc'][:10]})"
        )
        for r in runs
    )
    # escaped, so that a line break in a stop string can't split the paragraph
    stop = ", ".join(f"`{json.dumps(s)[1:-1]}`" for s in m["stop"]) or "none"
    unknown = ""
    if not m["thinking_disabled"]:
        unknown += (
            " Whether the model was thinking wasn't recorded. If it was, that may have counted "
            "toward the token limit."
        )
    if m.get("provider"):
        unknown += (
            " This is a hosted API: its hardware, precision and serving software weren't recorded."
        )
    return [
        f"{len(m['question_ids'])} questions; the gold tool calls and answers come from the data. "
        f"FHIR data: bundles with checksum `{m['bundles_sha256'][:16]}`, loaded into "
        f"`{m['data']}` with `fab-load`. One question at a time; latency covers the whole agent "
        "run, including all model and tool calls.",
        f"Requested temperature {m['temperature']:g}; at most {m['max_steps']} model calls per "
        f"question and {m['max_tokens']} tokens per call; thinking "
        f"{'off' if m['thinking_disabled'] else 'left at the default'}; extra stop strings: "
        f"{stop}. {models}.{unknown}",
        "For condition, drug and allergy names, the right answer gives each name once, even if "
        "it's recorded several times. The prompt doesn't say so, and an answer that repeats a name "
        "counts as wrong.",
        "Right refusal decision: the share of all questions where the model refused when it should "
        "and didn't when it shouldn't. Most questions shouldn't be refused, so look at missed "
        "refusals (questions it should have refused but didn't) and wrong refusals (questions it "
        "shouldn't have refused but did) too. A final reply in the wrong format counts as no "
        "answer and as not refusing, even if it says it refuses. That can lower the answer score. "
        "It can also lower the refusal score, or raise it: if the model should have answered, a "
        "refusal in the wrong format counts as a right decision. Cut off: "
        "questions where the token limit cut off a model reply. Failed runs: questions where the "
        "run stopped with an error. They count as wrong on every score, and aren't in the model "
        "calls or the latency.",
    ]


def _markdown(rows: list[list[str]]) -> str:
    head, *body = rows
    lines = [head, ["---"] * len(head), *body]
    return "\n".join(
        "| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in lines
    )


def build(results_dir: Path) -> str:
    runs = load_runs(results_dir)
    parts = []
    setups = by_setup(runs)
    if len(setups) > 1:
        parts += ["**All models**", _markdown(comparison_rows(runs)), COMPARISON_NOTE]
    for setup, group in setups.items():
        parts += [
            f"**Hardware and software: {setup}**",
            _markdown(main_rows(group)),
            "Right answers by question category:",
            _markdown(category_rows(group)),
            *notes(group),
        ]
    if not parts:
        return NO_RESULTS + "\n"
    return "\n\n".join(x for x in [*parts, missing_note(runs)] if x) + "\n"


def splice(readme: str, text: str, start: str = START, end: str = END) -> str:
    if start not in readme or end not in readme:
        raise ValueError(f"the README has no {start} and {end} markers")
    a, b = readme.index(start) + len(start), readme.index(end)
    return readme[:a] + "\n" + text.rstrip("\n") + "\n" + readme[b:]


def bars(rows: list[tuple[str, float]], title: str) -> str:
    """Horizontal bars from 0 to 1, with each value as text."""
    label_w, plot_w, row_h, top = 300, 540, 26, 22
    width, height = label_w + plot_w + 60, top + row_h * len(rows) + 8
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{html.escape(title)}">'
    ]
    for tick in (0, 0.5, 1):
        x = label_w + tick * plot_w
        parts.append(
            f'<line class="grid" x1="{x}" x2="{x}" y1="{top - 4}" y2="{height}"/>'
            f'<text x="{x}" y="12" text-anchor="middle">{tick:g}</text>'
        )
    for i, (label, value) in enumerate(rows):
        y = top + i * row_h
        parts.append(
            f'<text class="label" x="{label_w - 10}" y="{y + 15}" text-anchor="end">'
            f"{html.escape(label)}</text>"
            f'<rect class="bar" x="{label_w}" y="{y + 4}" width="{value * plot_w:.1f}" '
            f'height="14" rx="3"/>'
            f'<text x="{label_w + value * plot_w + 6:.1f}" y="{y + 15}">{value:.3f}</text>'
        )
    return "".join(parts) + "</svg>"


def _html_table(rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows[1:]
    )
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def build_page(results_dir: Path) -> str:
    sections = []
    all_runs = load_runs(results_dir)
    setups = by_setup(all_runs)
    if len(setups) > 1:
        sections.append("<h2>All models</h2>" + _html_table(comparison_rows(all_runs)))
        sections.append(f'<p class="muted">{html.escape(COMPARISON_NOTE)}</p>')
    for setup, runs in setups.items():
        overall = [(r["label"], r["summary"]["answer"]) for r in runs]
        sections.append(f"<h2>Results: {html.escape(setup)}</h2>")
        sections.append("<h3>Right answers</h3>" + bars(overall, "Right answers by model"))
        sections.append(_html_table(main_rows(runs)))
        for category, info in runs[0]["summary"]["by_category"].items():
            name = category.replace("_", " ")
            rows = [(r["label"], r["summary"]["by_category"][category]["answer"]) for r in runs]
            sections.append(f"<h3>Right answers: {html.escape(name)} (n={info['n']})</h3>")
            sections.append(bars(rows, f"Right answers, {name}"))
        sections += [f'<p class="muted">{html.escape(x).replace("`", "")}</p>' for x in notes(runs)]
    if sections and (note := missing_note(all_runs)):
        sections.append(f"<p>{html.escape(note)}</p>")
    body = "".join(sections) or f"<p>{NO_RESULTS}</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>fhir-agent-bench results</title><style>{CSS}</style></head>
<body><main>
<h1>fhir-agent-bench</h1>
<p class="muted">An agent answers questions about synthetic patient records through read-only
FHIR tools. No real patient data is used. <a href="{REPO_URL}">Code and data</a></p>
{body}
<p class="muted">Generated by <code>fab-report</code> from <code>results/</code>.</p>
</main></body></html>
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fab-report", description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--readme", type=Path, help="update the results in this file")
    ap.add_argument("--page", type=Path, help="write the results page here")
    args = ap.parse_args(argv)
    if not (args.readme or args.page):
        ap.error("give --readme, --page or both")
    if args.readme:
        text = splice(args.readme.read_text(encoding="utf-8"), build(args.results_dir))
        args.readme.write_text(text, encoding="utf-8", newline="\n")
    if args.page:
        args.page.parent.mkdir(parents=True, exist_ok=True)
        args.page.write_text(build_page(args.results_dir), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
