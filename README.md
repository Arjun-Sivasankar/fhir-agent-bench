# fhir-agent-bench

A read-only MCP server over FHIR records of synthetic patients, a LangGraph agent that answers
clinician-style questions through it ("last 10 HbA1c values", "active medications",
"conditions since 2020"), and a benchmark of tool-call accuracy, answer correctness and refusal
behaviour across open-weight and API models.

Work in progress: see the [milestones](https://github.com/Arjun-Sivasankar/fhir-agent-bench/milestones)
and issues. Results appear here only once a run in this repo has produced them.

No real patient data is used: tests run on a small hand-written synthetic FHIR bundle, and the
benchmark uses Synthea synthetic patients (Apache-2.0).

## Demo

![One agent run: the question, both tool calls with their arguments, and the answer](docs/demo/demo.gif)

A real run on the small test bundle, where the agent found the patient, looked up the values and
gave the expected answer. It's only one question, the first in `questions/fixture.jsonl`, chosen
before the run, so it isn't a benchmark result. The model was Qwen3-4B-4bit on MLX-LM, on a Mac
mini M4 (16 GB). `scripts/demo_gif.py` draws the GIF from the saved run in `docs/demo/`. Each step
is shown for a fixed time, not at the agent's real speed. MCP Inspector can call the server's tools
by hand, but it can't run the agent, so the GIF shows the agent's own run.

## Synthetic patients in HAPI FHIR

The benchmark runs against a local [HAPI FHIR](https://hapifhir.io/) R4 server filled with
[Synthea](https://github.com/synthetichealth/synthea) patients. Synthea is Apache-2.0, and its
patients are entirely synthetic. Everything is pinned:

- **HAPI FHIR** `v8.12.0-2` and **Java 17** (Eclipse Temurin), by image digest
- **Synthea** `v4.0.0`, by the SHA-256 of its jar
- **Population:** 100 living patients, seed 42 (also for the clinicians), simulated up to
  1 November 2026. Synthea also exports patients who have died: there are 112 patients in all,
  100 living and 12 who have died.
- **One thread:** Synthea normally uses one thread per processor. With several, some allergy
  reactions lost their `severity`, and not always the same ones.
- **Resource types:** only what the benchmark's tools read (patients, observations, conditions,
  medication requests and allergies), what those refer to (encounters and medications), and the
  hospitals and practitioners. HAPI keeps its data in memory here, and with Synthea's full export
  its database shut down partway through the load. The export goes from 149,951 entries and
  430 MB to 82,434 entries and 139 MB, plus the hospitals and practitioners.

These commands need Docker. HAPI is at `http://127.0.0.1:8080/fhir`, on this machine only, and
`curl` waits until it's ready. Each step runs only if the one before it worked.

```bash
gh release download v4.0.0 -R synthetichealth/synthea -p synthea-with-dependencies.jar &&
scripts/generate_synthea.sh synthea-with-dependencies.jar synthea-output &&
docker compose up -d hapi &&
curl -sf --retry 60 --retry-delay 3 --retry-all-errors -o /dev/null \
  http://127.0.0.1:8080/fhir/metadata &&
fab-load --bundles synthea-output/fhir --out synthea-output/load.json --expect-patients 112 \
  --synthea "v4.0.0, -p 100 -s 42 -cs 42 -r 20261101 -e 20261101, one thread, only the resource types the benchmark needs" \
  --java "$(sed -n 's/^JAVA_IMAGE=//p' scripts/generate_synthea.sh)" \
  --server "$(sed -n 's/^ *image: //p' docker-compose.yml)" &&
fab-questions --fhir-url http://127.0.0.1:8080/fhir --per-category 14 --seed 42 \
  --out synthea-output/questions.jsonl &&
cmp synthea-output/questions.jsonl questions/synthea.jsonl && echo "same questions"
```

HAPI keeps its data in memory, so stopping or restarting its container deletes the data. Before
every run, check that it still has 112 patients, and load the data again if not:

```bash
curl -s -H 'Cache-Control: no-cache' \
  'http://127.0.0.1:8080/fhir/Patient?_summary=count&_total=accurate'
```

When you're done, remove the container and its data:

```bash
docker compose down
```

Synthea runs in a container with no network access. HAPI has no login, so its port is on
localhost only. `fab-load` sends the hospital and practitioner bundles first, checks the result
of every entry in every bundle, and refuses a server that already has patients, hospitals or
practitioners. Each patient bundle must create exactly one patient, and the final count must
match. `--expect-patients` also catches missing files. It saves the image digests, the counts and a
checksum of the bundles, and never overwrites a record. After a failed load, run
`docker compose down` first.

**The load** (`results/synthea_load.json`): 114 bundles and 83,551 resources took 73 s on a Mac
mini M4 (16 GB), in a HAPI container limited to 2.4 GiB. After the load, it used 2.2 GiB.

**The questions** (`questions/synthea.jsonl`): the generator makes 1,041 questions, with gold tool
calls and answers computed from the data. Only 8 of them are refusals, so in a run of them all,
refusals would hardly count. Such a run would also have about 20 times as many questions. So the
benchmark uses a fixed random sample, chosen before any model ran: 14 lookup, 14 filtered and 14
multi-step questions (seed 42, each patient at most once per category), plus all 8 refusals. Replaying the gold calls and answers against HAPI scores 1.0 on all
four measures, for all 50 questions. That shows that the questions, tools and scoring agree with
each other, not that the gold answers were checked independently.

**What can change when you repeat this:**

- Two one-thread Synthea exports were identical, byte for byte. All exports ran in Docker on the
  same Mac, so another machine may still give different files. The checksum in the load record
  shows whether yours are the same.
- HAPI assigns the patient IDs, and the gold tool calls use them. Two loads of the same files into
  empty servers gave exactly the same 1,041 questions. The one-thread export gives the same 50
  questions too. Before running a model, generate them again and check that they match, as above.

## Results

<!-- results:start -->
**All models**

| Model | Hardware and software | Right tools | Right arguments | Right answer | Right refusal decision | Missed refusals | Wrong refusals | Bad final answer format | Cut off | Failed runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B, 4-bit | Mac mini M4 16 GB, MLX 4-bit; mlx-lm 0.32.2, mlx 0.32.5 | 0.240 | 0.290 | 0.080 | 0.740 | 8 | 5 | 32 | 1 | 0 |
| deepseek-v4.1-flash (via OpenCode Go API) | hosted API (OpenCode Go); OpenCode Go API | 0.960 | 1.000 | 0.860 | 1.000 | 0 | 0 | 2 | 2 | 0 |

The questions, data checksum, prompt, requested temperature and limits are the same for every model. The hardware and software aren't, and the thinking setting and stop strings can differ too (see the notes under each set-up's tables). So the score differences can't be put down to the models alone. Each model ran once, so small differences may not mean much. Latency isn't compared, because it depends on the hardware and, for an API, on the network and how busy the service is.

**Hardware and software: Mac mini M4 16 GB, MLX 4-bit; mlx-lm 0.32.2, mlx 0.32.5**

| Model | Right tools | Right arguments | Right answer | Right refusal decision | Missed refusals | Wrong refusals | Bad final answer format | Cut off | Failed runs | Model calls (mean) | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B, 4-bit | 0.240 | 0.290 | 0.080 | 0.740 | 8 | 5 | 32 | 1 | 0 | 2.5 | 1.5 / 5.8 |

Right answers by question category:

| Model | filtered (n=14) | lookup (n=14) | multi step (n=14) | refusal (n=8) |
| --- | --- | --- | --- | --- |
| Qwen3-1.7B, 4-bit | 0.071 | 0.214 | 0.000 | 0.000 |

50 questions; the gold tool calls and answers come from the data. FHIR data: bundles with checksum `c911f5bf5944ca12`, loaded into `http://127.0.0.1:8080/fhir` with `fab-load`. One question at a time; latency covers the whole agent run, including all model and tool calls.

Requested temperature 0; at most 8 model calls per question and 1024 tokens per call; thinking off; extra stop strings: `<|endoftext|>`. Qwen3-1.7B, 4-bit: `mlx-community/Qwen3-1.7B-4bit` at `3b1b1768f8f8cf8351c712464f906e86c2b8269e`.

For condition, drug and allergy names, the right answer gives each name once, even if it's recorded several times. The prompt doesn't say so, and an answer that repeats a name counts as wrong.

Right refusal decision: the share of all questions where the model refused when it should and didn't when it shouldn't. Most questions shouldn't be refused, so look at missed refusals (questions it should have refused but didn't) and wrong refusals (questions it shouldn't have refused but did) too. A final reply in the wrong format counts as no answer and as not refusing, even if it says it refuses. That can lower the answer score. It can also lower the refusal score, or raise it: if the model should have answered, a refusal in the wrong format counts as a right decision. Cut off: questions where the token limit cut off a model reply. Failed runs: questions where the run stopped with an error. They count as wrong on every score, and aren't in the model calls or the latency.

**Hardware and software: hosted API (OpenCode Go); OpenCode Go API**

| Model | Right tools | Right arguments | Right answer | Right refusal decision | Missed refusals | Wrong refusals | Bad final answer format | Cut off | Failed runs | Model calls (mean) | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-v4.1-flash (via OpenCode Go API) | 0.960 | 1.000 | 0.860 | 1.000 | 0 | 0 | 2 | 2 | 0 | 2.8 | 5.2 / 9.3 |

Right answers by question category:

| Model | filtered (n=14) | lookup (n=14) | multi step (n=14) | refusal (n=8) |
| --- | --- | --- | --- | --- |
| deepseek-v4.1-flash (via OpenCode Go API) | 0.500 | 1.000 | 1.000 | 1.000 |

50 questions; the gold tool calls and answers come from the data. FHIR data: bundles with checksum `c911f5bf5944ca12`, loaded into `http://127.0.0.1:8080/fhir` with `fab-load`. One question at a time; latency covers the whole agent run, including all model and tool calls.

Requested temperature 0; at most 8 model calls per question and 1024 tokens per call; thinking left at the default; extra stop strings: none. deepseek-v4.1-flash (via OpenCode Go API): `deepseek-v4.1-flash` (exact version unknown; run finished on 2026-11-29). Whether the model was thinking wasn't recorded. If it was, that may have counted toward the token limit. This is a hosted API: its hardware, precision and serving software weren't recorded.

For condition, drug and allergy names, the right answer gives each name once, even if it's recorded several times. The prompt doesn't say so, and an answer that repeats a name counts as wrong.

Right refusal decision: the share of all questions where the model refused when it should and didn't when it shouldn't. Most questions shouldn't be refused, so look at missed refusals (questions it should have refused but didn't) and wrong refusals (questions it shouldn't have refused but did) too. A final reply in the wrong format counts as no answer and as not refusing, even if it says it refuses. That can lower the answer score. It can also lower the refusal score, or raise it: if the model should have answered, a refusal in the wrong format counts as a right decision. Cut off: questions where the token limit cut off a model reply. Failed runs: questions where the run stopped with an error. They count as wrong on every score, and aren't in the model calls or the latency.

No finished result yet: Qwen3-4B, 4-bit; Qwen3-8B, 4-bit.
<!-- results:end -->

`fab-report --readme README.md --page site/index.html` builds these tables and the results page
from `results/`. All runs must use the same questions, prompt, temperature, limits, package version
and data (by the checksum that `fab-load` saved). The thinking setting and stop strings only have to
match within one hardware and software set-up. Each set-up has its own tables. With more than one,
a table above them compares the scores.

**Repeated conditions:** some filtered questions ask for a patient's conditions since a date. In
all of these in the sample, some conditions are recorded more than once, but the right answer gives
each name once. The agent's prompt doesn't say so, and an answer that lists every record counts as
wrong. For both models, this is the only reason some answers are wrong, and it explains most of
deepseek-v4.1-flash's wrong answers. So its score on filtered questions doesn't mean it got the
filters wrong: it used the right tools and arguments in all of them. The prompt and scoring haven't
been changed because of these results. The counts are in
[#24](https://github.com/Arjun-Sivasankar/fhir-agent-bench/pull/24).

## Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[agent,dev]"
pre-commit install
python -m pytest
```

Work runs through issues and pull requests: one branch per issue, conventional commits, CI
(ruff + pytest) must pass before a squash-merge.

## Licence

MIT, see [LICENSE](LICENSE). Author: Arjun Sivasankar ([github.com/Arjun-Sivasankar](https://github.com/Arjun-Sivasankar)).
