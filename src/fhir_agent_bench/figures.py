"""Figures for the README: `fab-figures`.

Draws three illustrations and four graphs as SVG files, each in a light and a dark version, and
writes the README's findings. Every result number and example answer comes from saved files:
`results/`, `questions/` and the load record. Every row is scored again first. Nothing is drawn if
the questions have changed since a run, if its rows or totals don't match the new scores, or if an
example no longer shows what the README says.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import textwrap
from collections import Counter
from html import escape
from math import isclose
from pathlib import Path

from .metrics import aggregate, answer_correct, score_run
from .questions import Question, clinical_name, ingredient, read_jsonl
from .report import METRICS, by_setup, load_runs, splice

START, END = "<!-- findings:start -->", "<!-- findings:end -->"
W = 820
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"

# Each model keeps its colour in every graph. The order keeps neighbouring colours apart for
# colour-blind readers, so models are drawn in this order too.
MODELS = (
    "synthea_qwen3-1.7b-4bit",
    "synthea_deepseek-v4.1-flash",
    "synthea_qwen3-4b-4bit",
    "synthea_qwen3-8b-4bit",
)
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "panel": "#f1f1ee",
        "card": "#ffffff",
        "line": "#c9c8c2",
        "grid": "#e4e3df",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#dddcd6",
        "accent": "#2a78d6",
        "wash": "#e3effc",
        "good": "#0ca30c",
        "bad": "#d03b3b",
        "models": ("#2a78d6", "#eb6834", "#1baf7a", "#eda100"),
    },
    "dark": {
        "surface": "#1a1a19",
        "panel": "#242423",
        "card": "#2e2e2c",
        "line": "#55554f",
        "grid": "#383835",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#45453f",
        "accent": "#3987e5",
        "wash": "#1d3350",
        "good": "#0ca30c",
        "bad": "#d03b3b",
        "models": ("#3987e5", "#d95926", "#199e70", "#c98500"),
    },
}
CATEGORIES = {
    "lookup": "Lookup: one kind of record",
    "filtered": "Filtered: only records since a date",
    "multi_step": "Multi-step: conditions and drugs together",
    "refusal": "Refusal: the agent should say no",
}
# Why an answer is wrong: (key, letter on the map, description). The first that applies counts.
REASONS = (
    ("failed", "E", "The run stopped with an error"),
    ("step_limit", "S", "No final reply: step limit reached"),
    ("cut_off", "C", "Final reply cut off by the token limit"),
    ("format", "F", "Final reply in the wrong format"),
    ("refusal", "R", "Wrong refusal decision"),
    ("repeats", "N", "Right names, but some repeated"),
    ("other", "O", "Other wrong answer"),
)
TOOLS = (
    "search_patients",
    "get_patient",
    "get_observations",
    "get_medications",
    "get_conditions",
    "get_allergies",
)
# The two real examples. Both are from the API model's run.
EXAMPLE_RUN, STEPS_ID, SCORING_ID = "synthea_deepseek-v4.1-flash", "q085", "q834"
_DATE_AT_END = re.compile(r"\s*(?:[-–—,:]\s*)?\(?\d{4}-\d{2}-\d{2}\)?\s*$")


# ------------------------------------------------------------------ data


def exact_name(gold: list[str], item: str) -> str | None:
    """The right name that `item` gives, or None. Only a date or a tag such as "(disorder)" at
    the end is ignored, or a drug's dose and form. This is stricter than the scoring, where any
    extra words are fine: "No gingivitis" isn't "Gingivitis" here."""
    name = clinical_name(_DATE_AT_END.sub("", item))
    for g in gold:
        if name.casefold() == g.casefold():
            return g
    try:
        drug = ingredient(name)
    except ValueError:
        return None
    # Only drug names start with a lower-case letter in the right answers.
    return drug if drug in gold else None


def only_repeats(question: Question, items: list[str]) -> bool:
    """True if a wrong list of names is wrong only because some names are repeated: every item
    gives a right name exactly, and the answer is right with each name listed once."""
    if question.answer_kind != "set":
        return False
    kept: dict[str | None, str] = {}
    for item in items:
        kept.setdefault(exact_name(question.answer, item), item)
    return (
        None not in kept
        and len(kept) < len(items)
        and answer_correct(question, list(kept.values()), False, [])
    )


def outcome(question: Question, row: dict) -> str:
    """'right', or the first reason in REASONS that applies."""
    if row["failed"]:
        return "failed"
    if row["answer"] == 1:
        return "right"
    run = row["run"]
    if run["hit_step_limit"]:
        return "step_limit"
    if not run["format_ok"]:
        return "cut_off" if run["finish_reasons"][-1:] == ["length"] else "format"
    if run["refused"] != (question.answer_kind == "refuse"):
        return "refusal"
    return "repeats" if only_repeats(question, run["answer_items"]) else "other"


def _same(a, b) -> bool:
    """Equal, apart from tiny rounding differences between computers."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return False
        return isclose(a, b, abs_tol=1e-9) or (a != a and b != b)  # NaN: no finished question
    return a == b


def _check_scores(run: dict, questions: dict[str, Question], rows: list[dict]):
    """Score the run again, and compare every row and total with what was saved."""
    name = run["name"]
    for row in rows:
        saved = {k: v for k, v in row.items() if k != "run"}
        if not _same(saved, score_run(questions[row["id"]], row["run"])):
            raise ValueError(f"{name}: {row['id']} doesn't get its saved scores")
    total = aggregate(rows)
    total["run_errors"] = sum(r["failed"] for r in rows)
    total["cut_off"] = sum("length" in r["run"].get("finish_reasons", []) for r in rows)
    if not _same(total, run["summary"]):
        raise ValueError(f"{name}'s rows don't add up to its saved totals")


def example(questions: dict[str, Question], runs: list[dict]) -> dict:
    """The run with both examples, after checking that they show what the README says."""
    run = next((r for r in runs if r["name"] == EXAMPLE_RUN), None)
    if run is None:
        raise ValueError(f"the examples need a finished {EXAMPLE_RUN} run")
    scores = {i: [run["rows"][i][m] for m, _ in METRICS] for i in (STEPS_ID, SCORING_ID)}
    reply = run["rows"][STEPS_ID]["run"]
    calls = [(c["tool"], sorted(c["args"])) for c in reply["calls"]]
    expected = [
        ("search_patients", ["name"]),
        ("get_observations", ["limit", "loinc_code", "patient_id"]),
    ]
    args = reply["calls"][-1]["args"] if calls == expected else {}
    if (
        scores[STEPS_ID] != [1, 1, 1, 1]
        or (args.get("loinc_code"), args.get("limit")) != ("4548-4", 3)
        or len(questions[STEPS_ID].answer) != 3
    ):
        raise ValueError(f"{STEPS_ID} no longer shows the steps in the README")
    if scores[SCORING_ID] != [1, 1, 0, 1] or run["outcomes"][SCORING_ID] != "repeats":
        raise ValueError(f"{SCORING_ID} is no longer an example of only repeated names")
    return run


def load(root: Path) -> tuple[dict[str, Question], list[dict]]:
    """The questions, and the finished runs with their rows and outcomes, in drawing order."""
    path = root / "questions" / "synthea.jsonl"
    questions = {q.id: q for q in read_jsonl(path)}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]  # as in runner.py
    runs = sorted(load_runs(root / "results"), key=lambda r: MODELS.index(r["name"]))
    for run in runs:
        name, meta = run["name"], run["meta"]
        if meta["questions_sha256"] != digest:
            raise ValueError(f"the questions have changed since {name}")
        text = (root / "results" / f"{name}.jsonl").read_text("utf-8")
        # not splitlines(), which also splits on characters that JSON allows in text
        rows = [json.loads(line) for line in text.split("\n") if line]
        if [r["id"] for r in rows] != meta["question_ids"]:
            raise ValueError(f"{name}'s rows don't match its questions")
        _check_scores(run, questions, rows)
        run["rows"] = {r["id"]: r for r in rows}
        run["outcomes"] = {i: outcome(questions[i], r) for i, r in run["rows"].items()}
    return questions, runs


# ------------------------------------------------------------------ drawing


class Svg:
    """A small SVG writer: shapes and text in one theme."""

    def __init__(self, theme: str, height: int, label: str):
        self.c, self.height, self.label = THEMES[theme], height, label
        self.parts: list[str] = []

    def rect(self, x, y, w, h, fill, stroke="none", r=8):
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}"/>'
        )

    def bar(self, x, y, w, h, fill):
        """A bar that is square at the baseline and rounded at its end."""
        r = min(4, w / 2)
        self.parts.append(
            f'<path d="M{x:g} {y:g}h{w - r:.1f}q{r:g} 0 {r:g} {r:g}v{h - 2 * r:g}'
            f'q0 {r:g} -{r:g} {r:g}h-{w - r:.1f}z" fill="{fill}"/>'
        )

    def text(self, x, y, value, size=14, fill="", weight=400, anchor="start", mono=False):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
            f'font-family="{MONO if mono else FONT}" '
            f'text-anchor="{anchor}" fill="{fill or self.c["ink"]}">{escape(str(value))}</text>'
        )

    def lines(self, x, y, value, width, size=14, fill="", step=0, mono=False) -> float:
        """Wrapped text, at most `width` characters per line. Returns the y after it."""
        for line in textwrap.wrap(value, width):
            self.text(x, y, line, size, fill or self.c["ink2"], mono=mono)
            y += step or size + 5
        return y

    def line(self, x1, y1, x2, y2, stroke, width=1):
        self.parts.append(
            f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{stroke}" '
            f'stroke-width="{width}"/>'
        )

    def arrow(self, x1, y1, x2, y2, both=False):
        """A horizontal or vertical arrow, with a head at one end or both."""
        c = self.c["ink2"]
        self.line(x1, y1, x2, y2, c, 2)
        dx, dy = (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        ends = [(x2, y2, dx, dy)] + ([(x1, y1, -dx, -dy)] if both else [])
        for x, y, i, j in ends:
            self.parts.append(
                f'<path d="M{x:g} {y:g}L{x - 8 * i - 5 * j:g} {y - 8 * j - 5 * i:g}'
                f'L{x - 8 * i + 5 * j:g} {y - 8 * j + 5 * i:g}z" fill="{c}"/>'
            )

    def mark(self, x, y, good: bool):
        """A round tick or cross, centred on (x, y)."""
        self.parts.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="10" fill="{self.c["good" if good else "bad"]}"/>'
        )
        self.tick(x, y) if good else self.cross(x, y)

    def tick(self, x, y):
        self._stroke(f"M{x - 5:g} {y:g}l3.5 4l6.5 -8")

    def cross(self, x, y):
        self._stroke(f"M{x - 4:g} {y - 4:g}l8 8m0 -8l-8 8")

    def _stroke(self, d):
        self.parts.append(
            f'<path d="{d}" fill="none" stroke="#ffffff" stroke-width="2.2" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def heading(self, title, subtitle) -> float:
        self.text(24, 38, title, 20, weight=650)
        return self.lines(24, 62, subtitle, 110, 14)

    def legend(self, y, runs) -> float:
        """One entry per model, on as many lines as needed. Returns the y after them."""
        x = 24
        for run in runs:
            width = 18 + 7.2 * len(run["label"])
            if x > 24 and x + width > W - 24:
                x, y = 24, y + 22
            self.rect(x, y - 11, 12, 12, self.model(run), r=3)
            self.text(x + 18, y, run["label"], 13, self.c["ink2"])
            x += width + 26
        return y + 20

    def value(self, x, y, text):
        """A value next to its bar, with an outline so that lines behind it don't cross it."""
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="13" font-family="{FONT}" '
            f'fill="{self.c["ink"]}" stroke="{self.c["surface"]}" stroke-width="5" '
            f'stroke-linejoin="round" paint-order="stroke">{escape(str(text))}</text>'
        )

    def model(self, run) -> str:
        return self.c["models"][MODELS.index(run["name"])]

    def __str__(self):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.height}" '
            f'width="{W}" height="{self.height}" role="img" aria-label="{escape(self.label)}">\n'
            f'<rect width="{W}" height="{self.height}" rx="12" fill="{self.c["surface"]}"/>\n'
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def _setups(runs: list[dict]) -> list[str]:
    """One line per model: what it ran on."""
    lines = []
    for run in runs:
        m = run["meta"]
        thinking = "off" if m["thinking_disabled"] else "at its default"
        text = f"{run['label']}: {m['hardware']}; {m['backend']}; thinking {thinking}."
        if m.get("provider"):
            text += " The API's hardware and precision are unknown."
        lines += textwrap.wrap(text, 120, subsequent_indent="   ")
    return lines


def _footer(svg: Svg, y: float, runs: list[dict]):
    for line in _setups(runs):
        svg.text(24, y, line, 12, svg.c["ink2"])
        y += 17


# ------------------------------------------------------------------ illustrations


def how_it_works(theme: str, record: dict, n_questions: int) -> Svg:
    svg = Svg(theme, 602, "How the parts of fhir-agent-bench fit together")
    svg.heading("How it fits together", "Set up once, ask every question, then score the answers.")
    c, w, xs = svg.c, 170, (36, 228, 420, 612)

    def band(y, h, label):
        svg.rect(16, y, W - 32, h, c["panel"], r=10)
        svg.text(36, y + 25, label, 14, c["ink2"], 600)

    def box(col, y, title, *lines, accent=False):
        stroke = c["accent"] if accent else c["line"]
        svg.rect(xs[col], y, w, 92, c["wash"] if accent else c["card"], stroke)
        svg.text(xs[col] + 12, y + 25, title, 15, weight=650)
        for i, line in enumerate(lines):
            svg.text(xs[col] + 12, y + 46 + 18 * i, line, 12.5, c["ink2"])

    band(82, 146, "1  Set up once")
    band(246, 146, "2  Ask each question")
    band(410, 146, "3  Score every answer")
    total = sum(record["created"].values())
    box(0, 122, "Synthea", "makes up patients,", "so no real people", "are in the data")
    box(1, 122, "HAPI FHIR server", "stores their records:", f"{record['patients']} patients,")
    svg.text(xs[1] + 12, 122 + 82, f"{total:,} resources", 12.5, c["ink2"])
    box(
        2,
        122,
        "Questions",
        f"{n_questions} questions, each",
        "with the right tool",
        "calls and answer",
    )
    box(0, 286, "Audit log", "saves every tool call", "with its arguments")
    box(
        1,
        286,
        "MCP server",
        f"{len(TOOLS)} read-only tools,",
        "the agent's only way",
        "to the records",
    )
    box(
        2,
        286,
        "Agent",
        "a LangGraph loop:",
        "ask the model, run its",
        "tool calls, repeat",
        accent=True,
    )
    box(3, 286, "Language model", "chooses the tools and", "writes the answer", "(local or an API)")
    box(
        2, 450, "Scorer", "compares the run with", "the right tool calls", "and answer", accent=True
    )
    box(3, 450, "Results", "saved rows, tables", "and these graphs")

    svg.arrow(xs[0] + w + 2, 168, xs[1] - 2, 168)
    svg.arrow(xs[1] + w + 2, 168, xs[2] - 2, 168)
    svg.arrow(xs[1] - 2, 332, xs[0] + w + 2, 332)
    svg.arrow(xs[1] + w + 2, 332, xs[2] - 2, 332, both=True)
    svg.arrow(xs[2] + w + 2, 332, xs[3] - 2, 332, both=True)
    svg.arrow(xs[2] + w + 2, 496, xs[3] - 2, 496)
    svg.arrow(xs[1] + w / 2, 216, xs[1] + w / 2, 284, both=True)
    svg.arrow(xs[2] + w / 2, 216, xs[2] + w / 2, 284)
    svg.arrow(xs[2] + w / 2, 380, xs[2] + w / 2, 448)
    svg.lines(xs[3] + 4, 152, "Pinned: versions, random seed and a checksum of the data", 22, 12.5)
    svg.lines(
        xs[0],
        480,
        "The model never sees the right answer. Only the scorer uses it, after the run.",
        46,
        13.5,
    )
    svg.text(
        24, 582, "The agent can read the records, but no tool can change them.", 12.5, c["ink2"]
    )
    return svg


def _arguments(args: dict) -> str:
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


def _checks(svg: Svg, x0: float, y: float, row: dict):
    """The four scores of one row, with a tick for 1 and a cross for anything less."""
    for i, (metric, title) in enumerate(METRICS):
        x = x0 + 172 * i
        svg.mark(x + 10, y - 5, row[metric] == 1)
        svg.text(x + 28, y, title, 13)


def one_question(theme: str, question: Question, run: dict) -> Svg:
    row = run["rows"][question.id]
    trace, reply = row["run"]["trace"], row["run"]
    answer = json.dumps(
        {"answer": reply["answer_items"], "refused": reply["refused"]}, ensure_ascii=False
    )
    steps = [("The question", [question.question], False)]
    for call in trace:
        found = "error" if call["is_error"] else f"{call['count']} found"
        steps.append(
            (f"The model asks for {call['tool']}", [_arguments(call["args"]), f"→ {found}"], True)
        )
    steps.append(("The model's final reply ends with", [answer], True))
    svg = Svg(theme, 92 + 94 * len(steps) + 124, f"Question {question.id}, step by step")
    svg.heading(
        f"One real question, step by step ({question.id})",
        f"{run['label']}. The patient is synthetic.",
    )
    c, y = svg.c, 88
    svg.line(44, y + 20, 44, y + 94 * len(steps) + 20, c["line"], 2)
    for i, (title, body, mono) in enumerate(steps, 1):
        svg.rect(72, y, W - 96, 80, c["card"], c["line"])
        svg.parts.append(f'<circle cx="44" cy="{y + 40:g}" r="15" fill="{c["accent"]}"/>')
        svg.text(44, y + 45, i, 14, "#ffffff", 650, "middle")
        svg.text(88, y + 25, title, 14.5, weight=650)
        for j, line in enumerate(body):
            svg.text(88, y + 47 + 20 * j, line, 13, c["ink2"], mono=mono and j == 0)
        y += 94
    svg.rect(72, y, W - 96, 80, c["wash"], c["accent"])
    svg.parts.append(f'<circle cx="44" cy="{y + 40:g}" r="15" fill="{c["accent"]}"/>')
    svg.text(44, y + 45, len(steps) + 1, 14, "#ffffff", 650, "middle")
    gold = json.dumps(question.answer, ensure_ascii=False)
    svg.text(88, y + 25, f"Scored against the right answer: {gold}", 14.5, weight=650)
    _checks(svg, 88, y + 57, row)
    svg.text(
        72,
        y + 106,
        f"This run made {row['steps']} model calls and took {row['latency_ms'] / 1000:.1f} s. "
        "It's one example, not a result.",
        12.5,
        c["ink2"],
    )
    return svg


def scoring_example(theme: str, question: Question, run: dict) -> Svg:
    """A real answer with repeated names, next to the right one."""
    row = run["rows"][question.id]
    items = row["run"]["answer_items"]
    top, step = 140, 34
    bottom = top + step * len(items)
    svg = Svg(theme, bottom + 156, f"How the answer to {question.id} was scored")
    svg.heading(f"How one answer is scored ({question.id})", question.question)
    c, seen = svg.c, set()
    svg.text(24, 118, f"{run['label']}: {len(items)} names", 14, weight=650)
    svg.text(500, 118, f"Right answer: {len(question.answer)} names", 14, weight=650)
    rows = {g: top + step * i for i, g in enumerate(question.answer)}
    for i, item in enumerate(items):
        y = top + step * i
        gold = exact_name(question.answer, item)
        again = gold in seen
        seen.add(gold)
        svg.parts.append(
            f'<path d="M372 {y + 13}C430 {y + 13} 442 {rows[gold] + 13} 498 {rows[gold] + 13}" '
            f'fill="none" stroke="{c["line"] if again else c["accent"]}" stroke-width="2"/>'
        )
        svg.rect(24, y, 348, 26, c["muted"] if again else c["wash"], r=6)
        svg.text(34, y + 18, item, 13)
        if again:
            svg.text(362, y + 18, "repeated", 12, c["ink2"], anchor="end")
    for gold, y in rows.items():
        svg.rect(500, y, 296, 26, c["wash"], r=6)
        svg.text(510, y + 18, gold, 13)
    svg.rect(24, bottom + 14, W - 48, 62, c["card"], c["line"])
    _checks(svg, 62, bottom + 50, row)
    svg.lines(
        24,
        bottom + 102,
        "Every condition is right, but an answer may not repeat a name, so it counts as wrong. "
        "The prompt doesn't tell the model this. The scoring hasn't been changed because of it.",
        112,
        13.5,
    )
    return svg


# ------------------------------------------------------------------ graphs


def _grid(svg: Svg, x0, width, top, bottom, ticks):
    for label, share in ticks:
        x = x0 + width * share
        svg.line(x, top, x, bottom, svg.c["grid"])
        svg.text(x, bottom + 18, label, 12, svg.c["ink2"], anchor="middle")


def records(theme: str, record: dict) -> Svg:
    created = record["created"]
    names = {
        "Observation": "Observations (such as labs)",
        "MedicationRequest": "Medication requests",
        "Condition": "Conditions",
        "AllergyIntolerance": "Allergies",
        "Patient": "Patients",
    }
    counts = [(names[k], created[k]) for k in sorted(names, key=lambda k: -created[k])]
    svg = Svg(theme, 310, "Types of synthetic record that the tools read")
    svg.heading(
        "The types of synthetic record that the tools read",
        f"{sum(n for _, n in counts):,} of the {sum(created.values()):,} resources on the server. "
        "The rest are visits, hospitals, staff and drug details.",
    )
    x0, width, top = 220, 500, 92
    most = counts[0][1]
    _grid(svg, x0, width, top, 266, [(f"{n:,}", n / most) for n in range(0, most, 20_000)])
    for i, (label, n) in enumerate(counts):
        y = top + 10 + 32 * i
        svg.text(x0 - 12, y + 14, label, 13.5, anchor="end")
        svg.bar(x0, y, max(width * n / most, 1), 18, svg.c["accent"])
        svg.text(x0 + width * n / most + 8, y + 14, f"{n:,}", 13)
    return svg


def scores(theme: str, questions: dict[str, Question], runs: list[dict]) -> Svg:
    group = 22 * len(runs) + 20
    svg = Svg(theme, 0, "Scores of each model")
    n = len(questions)
    y = svg.heading(
        "How each model scored",
        f"Average over {n} questions, one run per model. 1 is the best score.",
    )
    top = svg.legend(y + 11, runs)
    bottom = top + group * len(METRICS)
    svg.height = round(bottom + 56 + 17 * len(_setups(runs)))
    x0, width = 220, 530
    _grid(svg, x0, width, top, bottom, [("0", 0), ("0.5", 0.5), ("1", 1)])
    never = sum(q.answer_kind != "refuse" for q in questions.values()) / n
    for i, (metric, title) in enumerate(METRICS):
        y = top + 10 + group * i
        svg.text(x0 - 12, y + 11 * len(runs) + 3, title, 13.5, anchor="end")
        for j, run in enumerate(runs):
            value = run["summary"][metric]
            if value:
                svg.bar(x0, y + 22 * j, width * value, 20, svg.model(run))
        if metric == "refusal_correct":
            x = x0 + width * never
            svg.line(x, y - 6, x, y + 22 * len(runs) + 2, svg.c["ink"], 2)
            svg.text(
                x - 4, y + 22 * len(runs) + 14, f"never refusing: {never:.2f}", 12, "", 400, "end"
            )
        for j, run in enumerate(runs):  # after the line, so that it can't cross a value
            value = run["summary"][metric]
            svg.value(x0 + width * value + 8, y + 22 * j + 15, f"{value:.3f}")
    _footer(svg, bottom + 44, runs)
    return svg


def question_map(theme: str, questions: dict[str, Question], runs: list[dict]) -> Svg:
    per = 34 * len(runs) + 40
    used = {o for run in runs for o in run["outcomes"].values()}
    key = [(letter, text) for k, letter, text in REASONS if k in used]
    top = 92
    bottom = top + per * len(CATEGORIES)
    rows = (len(key) + 2) // 2  # two per line, after the tick
    footer = bottom + 26 + 28 * rows
    svg = Svg(theme, round(footer + 10 + 17 * len(_setups(runs))), "Every question, by result")
    svg.heading(
        f"All {len(questions)} questions, one square each",
        "Coloured squares are right answers. Each column is the same question for every model.",
    )
    c = svg.c
    for i, (category, title) in enumerate(CATEGORIES.items()):
        ids = [q.id for q in questions.values() if q.category == category]
        y = top + per * i
        svg.text(24, y + 14, title, 14, weight=650)
        for j, run in enumerate(runs):
            yy = y + 26 + 34 * j
            svg.text(24, yy + 18, run["label"], 12.5, c["ink2"])
            for k, qid in enumerate(ids):
                _square(svg, 316 + 30 * k, yy, run["outcomes"][qid], svg.model(run))
            right = sum(run["outcomes"][q] == "right" for q in ids)
            svg.text(316 + 30 * len(ids) + 6, yy + 19, f"{right} of {len(ids)}", 13)
    for i, (letter, text) in enumerate([("", "Right answer"), *key]):
        x, y = 24 + 390 * (i % 2), bottom + 4 + 28 * (i // 2)
        if letter:
            svg.rect(x, y, 20, 20, c["muted"], r=4)
            svg.text(x + 10, y + 15, letter, 12, weight=650, anchor="middle")
        else:
            for j, run in enumerate(runs):
                svg.rect(x + 24 * j, y, 20, 20, svg.model(run), r=4)
                svg.tick(x + 24 * j + 10, y + 10)
            x += 24 * (len(runs) - 1)
        svg.text(x + 28, y + 15, text, 13, c["ink2"])
    _footer(svg, footer, runs)
    return svg


def _square(svg: Svg, x, y, result, colour):
    if result == "right":
        svg.rect(x, y, 26, 26, colour, r=5)
        svg.tick(x + 13, y + 13)
    else:
        svg.rect(x, y, 26, 26, svg.c["muted"], r=5)
        letter = next(letter for key, letter, _ in REASONS if key == result)
        svg.text(x + 13, y + 18, letter, 13, weight=650, anchor="middle")


def wrong_answers(theme: str, runs: list[dict]) -> Svg:
    counts = {r["name"]: Counter(r["outcomes"].values()) for r in runs}
    reasons = [(k, text) for k, _, text in REASONS if any(n[k] for n in counts.values())]
    group = 22 * len(runs) + 18
    most = max((counts[r["name"]][k] for r in runs for k, _ in reasons), default=1)
    svg = Svg(theme, 0, "Why answers were wrong")
    wrong = [f"{r['label']}: {len(r['outcomes']) - counts[r['name']]['right']}" for r in runs]
    y = svg.heading(
        "Why answers were wrong",
        f"Wrong answers out of {len(runs[0]['outcomes'])} questions ({'; '.join(wrong)}). Each "
        "one counts once, under the first reason that applies, from top to bottom.",
    )
    top = svg.legend(y + 11, runs)
    bottom = top + group * len(reasons)
    svg.height = round(bottom + 56 + 17 * len(_setups(runs)))
    x0, width = 290, 460
    step = 10 if most > 12 else 2
    _grid(svg, x0, width, top, bottom, [(str(n), n / most) for n in range(0, most + 1, step)])
    for i, (key, text) in enumerate(reasons):
        y = top + 9 + group * i
        svg.text(x0 - 12, y + 11 * len(runs) + 3, text, 13.5, anchor="end")
        for j, run in enumerate(runs):
            n = counts[run["name"]][key]
            if n:
                svg.bar(x0, y + 22 * j, width * n / most, 20, svg.model(run))
            svg.text(x0 + width * n / most + 8, y + 22 * j + 15, n, 13)
    _footer(svg, bottom + 44, runs)
    return svg


# ------------------------------------------------------------------ output


def build_figures(root: Path) -> dict[str, str]:
    """File name -> SVG text, for every figure in both themes."""
    questions, runs = load(root)
    record = json.loads((root / "results" / "synthea_load.json").read_text("utf-8"))
    for run in runs:
        if run["meta"]["bundles_sha256"] != record["bundles_sha256"]:
            raise ValueError(f"{run['name']} used other data than the load record")
    shown = example(questions, runs)
    out = {}
    for theme in THEMES:
        for name, svg in {
            "how-it-works": how_it_works(theme, record, len(questions)),
            "one-question": one_question(theme, questions[STEPS_ID], shown),
            "scoring": scoring_example(theme, questions[SCORING_ID], shown),
            "records": records(theme, record),
            "scores": scores(theme, questions, runs),
            "question-map": question_map(theme, questions, runs),
            "wrong-answers": wrong_answers(theme, runs),
        }.items():
            out[f"{name}-{theme}.svg"] = str(svg)
    return out


def picture(name: str, alt: str) -> str:
    """Markdown for a figure that follows the reader's light or dark mode on GitHub."""
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/{name}-dark.svg">\n'
        f'  <img alt="{escape(alt)}" src="docs/figures/{name}-light.svg">\n'
        "</picture>"
    )


def findings(root: Path) -> str:
    """The README's findings: the result graphs, with what they show in words."""
    questions, runs = load(root)
    n = len(questions)
    never = sum(q.answer_kind != "refuse" for q in questions.values()) / n
    right, by_category, refusals, wrong = [], [], [], []
    for run in runs:
        label, s, results = run["label"], run["summary"], run["outcomes"]
        count = Counter(results.values())
        right.append(f"{label}: {count['right']} of {n}")
        parts = []
        for category in CATEGORIES:
            ids = [q.id for q in questions.values() if q.category == category]
            good = sum(results[i] == "right" for i in ids)
            parts.append(f"{category.replace('_', '-')} {good} of {len(ids)}")
        by_category.append(f"{label}: {', '.join(parts)}")
        refusals.append(
            f"{label}: {s['refusal_correct']:.3f}, with {s['missed_refusals']} missed and "
            f"{s['false_refusals']} wrong refusals"
        )
        reasons = [f"{text.lower()}: {count[key]}" for key, _, text in REASONS if count[key]]
        wrong.append(f"{label}: {n - count['right']} wrong ({'; '.join(reasons)})")
    limits = "- Each model ran once, so small differences may not mean much."
    if len(by_setup(runs)) > 1:
        limits += (
            " Not all the models ran on the same hardware and software. Between different "
            "set-ups, the thinking settings and stop strings can differ too (see the full "
            "tables), so a gap can't be put down to the models alone."
        )
    scores_alt = "Scores of each model. Right answers: " + "; ".join(right)
    return "\n\n".join(
        [
            picture("scores", scores_alt),
            "- **Right answers:** " + "; ".join(right) + ".\n"
            "- **Refusal decisions:** "
            + "; ".join(refusals)
            + f". Never refusing anything would score {never:.2f}, so this score says little "
            f"without the two counts.\n{limits}",
            picture("question-map", "Every question by result. " + "; ".join(by_category)),
            "\n".join(f"- {text}." for text in by_category),
            picture("wrong-answers", "Why answers were wrong. " + "; ".join(wrong)),
            "\n".join(f"- {text}." for text in wrong)
            + "\n- **How they're counted:** each wrong answer counts once, under the first reason "
            "that applies. So if a question should be refused and the reply is in the wrong "
            "format, it counts as wrong format here, but as a missed refusal above.\n"
            "- **Right names, but some repeated:** these answers would be right with each "
            "name listed only once. The prompt doesn't say to do that, so they don't show that "
            "the model read the wrong records. They still count as wrong answers.",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="fab-figures", description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."), help="the repository folder")
    args = ap.parse_args(argv)
    figures, text = build_figures(args.root), findings(args.root)
    readme = args.root / "README.md"
    new = splice(readme.read_text(encoding="utf-8"), text, START, END)
    out = args.root / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, svg in figures.items():
        (out / name).write_text(svg, encoding="utf-8", newline="\n")
    readme.write_text(new, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
