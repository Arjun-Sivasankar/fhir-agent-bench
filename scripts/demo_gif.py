"""Draw docs/demo/demo.gif from a saved agent run. Needs Pillow (not a project dependency):

    uv run --with pillow python scripts/demo_gif.py

Everything shown comes from the run's files and its question: the tool calls with their arguments
and number of results, the answer, the scores, the model and the hardware. The steps appear at a
fixed pace, not at their real speed, so the time the agent took is shown as a number.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs" / "demo"
SIZE = (960, 470)
BACKGROUND, TEXT, DIM = "#10151c", "#e6edf3", "#8b98a5"
BLUE, GREEN = "#6cb6ff", "#57d38c"
MARGIN, LINE = 28, 34


def read_run(folder: Path = DEMO, name: str = "demo_q001") -> tuple[dict, dict, dict]:
    """The one question, its result row and the run's settings."""
    meta = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))["meta"]
    rows = (folder / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    if len(rows) != 1:
        raise ValueError(f"expected one row, found {len(rows)}")
    row = json.loads(rows[0])
    lines = (ROOT / meta["questions"]).read_text(encoding="utf-8").splitlines()
    question = next(q for q in map(json.loads, lines) if q["id"] == row["id"])
    return question, row, meta


def found(count: int) -> str:
    return f"{count} result" if count == 1 else f"{count} results"


def script(question: dict, row: dict) -> list[tuple[str, str]]:
    """The lines to show, in order, as (text, colour)."""
    run = row["run"]
    lines = [(f"Question: {question['question']}", TEXT)]
    for call in run["trace"]:
        args = ", ".join(f"{k}={json.dumps(v)}" for k, v in call["args"].items())
        outcome = "error" if call["is_error"] else found(call["count"])
        lines.append((f"tool call  {call['tool']}({args})", BLUE))
        lines.append((f"           -> {outcome}", DIM))
    answer = ", ".join(run["answer_items"]) if run["answer_items"] else "(no answer)"
    lines.append((f"Answer:   {answer}", GREEN))
    gold = question["answer"]
    lines.append((f"Expected: {', '.join(map(str, gold))} (answer score {row['answer']:g})", DIM))
    return lines


def frame(lines: list[tuple[str, str]], row: dict, meta: dict) -> Any:
    from PIL import Image, ImageDraw, ImageFont  # only needed to draw

    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    body, small = ImageFont.load_default(size=20), ImageFont.load_default(size=15)
    draw.text((MARGIN, 18), "fhir-agent-bench: a real agent run, replayed", fill=DIM, font=body)
    for i, (text, colour) in enumerate(lines):
        draw.text((MARGIN, 64 + i * LINE), text, fill=colour, font=body)
    seconds = row["latency_ms"] / 1000
    notes = [
        f"{meta['model']} | {meta['backend']} | {meta['hardware']}",
        f"Built-in synthetic records. The agent took {seconds:.1f} s, but each step is shown for "
        "a fixed time.",
    ]
    for i, note in enumerate(notes):
        draw.text((MARGIN, SIZE[1] - 62 + i * 24), note, fill=DIM, font=small)
    return image


def main() -> None:
    question, row, meta = read_run()
    lines = script(question, row)
    frames = [frame(lines[:n], row, meta) for n in range(1, len(lines) + 1)]
    durations = [1500] * (len(frames) - 1) + [5000]  # ms; the last frame stays longer
    frames[0].save(
        DEMO / "demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"{DEMO / 'demo.gif'}: {len(frames)} frames")


if __name__ == "__main__":
    main()
