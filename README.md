# fhir-agent-bench

A read-only MCP server over FHIR records of synthetic patients, a LangGraph agent that answers
clinician-style questions through it ("last 10 HbA1c values", "active medications",
"conditions since 2020"), and a benchmark of tool-call accuracy, answer correctness and refusal
behaviour across open-weight and API models.

Work in progress: see the [milestones](https://github.com/Arjun-Sivasankar/fhir-agent-bench/milestones)
and issues. Results appear here only once a run in this repo has produced them.

No real patient data is used: tests run on a small hand-written synthetic FHIR bundle, and the
benchmark uses Synthea synthetic patients (Apache-2.0).

## Synthetic patients in HAPI FHIR

The benchmark runs against a local [HAPI FHIR](https://hapifhir.io/) R4 server filled with
[Synthea](https://github.com/synthetichealth/synthea) patients. Synthea is Apache-2.0, and its
patients are entirely synthetic. Everything is pinned:

- **HAPI FHIR** `v8.12.0-2` and **Java 17** (Eclipse Temurin), by image digest
- **Synthea** `v4.0.0`, by the SHA-256 of its jar
- **Population:** 100 living patients, seed 42 (also for the clinicians), simulated up to
  1 November 2026. Synthea also exports patients who have died: there are 112 patients in all,
  100 living and 12 who have died.
- **Resource types:** only what the benchmark's tools read (patients, observations, conditions,
  medication requests and allergies), what those refer to (encounters and medications), and the
  hospitals and practitioners. HAPI keeps its data in memory here, and with Synthea's full export
  its database shut down partway through the load. The export goes from 149,951 entries and
  430 MB to 82,434 entries and 139 MB, plus the hospitals and practitioners.

```bash
gh release download v4.0.0 -R synthetichealth/synthea -p synthea-with-dependencies.jar
scripts/generate_synthea.sh synthea-with-dependencies.jar synthea-output   # needs Docker
docker compose up -d hapi       # http://127.0.0.1:8080/fhir, this machine only
curl -sf --retry 60 --retry-delay 3 --retry-all-errors -o /dev/null \
  http://127.0.0.1:8080/fhir/metadata                      # wait until it's ready
fab-load --bundles synthea-output/fhir --out results/synthea_load.json \
  --synthea "v4.0.0, -p 100 -s 42 -cs 42 -r 20261101 -e 20261101, only the types needed" \
  --java "$(sed -n 's/^JAVA_IMAGE=//p' scripts/generate_synthea.sh)" \
  --server "$(sed -n 's/^ *image: //p' docker-compose.yml)"
fab-questions --fhir-url http://127.0.0.1:8080/fhir --per-category 14 --seed 42 \
  --out questions/synthea.jsonl
docker compose down             # deletes the server's data; load it again into a new --out file
```

Synthea runs in a container with no network access. HAPI has no login, so its port is on
localhost only. `fab-load` sends the hospital and practitioner bundles first, checks the result
of every entry in every bundle, refuses a server that already has patients, hospitals or
practitioners, and compares the final patient count. It saves the image digests, the counts and a
checksum of the bundles, and never overwrites a record. After a failed load, run
`docker compose down` first.

**The load** (`results/synthea_load.json`): 114 bundles and 83,551 resources took 69 s on a Mac
mini M4 (16 GB), in a HAPI container limited to 2.4 GiB. After the load, it used 2.1 GiB.

**The questions** (`questions/synthea.jsonl`): the generator makes 1,041 questions, with gold tool
calls and answers computed from the data. Running them all would take hours per model, and only 8
of them are refusals. So the benchmark uses a fixed random sample, chosen before any model ran:
14 lookup, 14 filtered and 14 multi-step questions (seed 42, each patient at most once per
category), plus all 8 refusals. Replaying the gold calls and answers against HAPI scores 1.0 on all
four measures, for all 50 questions.

**What can change when you repeat this:**

- In four Synthea exports with these settings, the only difference was one allergy's reaction
  `severity`, which was missing in one of them. The benchmark doesn't read that field, but the
  checksum in the load record changes with it.
- HAPI assigns the patient IDs, and the gold tool calls use them. Two loads of the same files into
  empty servers gave exactly the same 1,041 questions. After a load, generate the questions again
  and check that they match (`git diff questions/synthea.jsonl`) before running a model.

## Results

<!-- results:start -->
No model runs have finished yet.
<!-- results:end -->

`fab-report --readme README.md --page site/index.html` builds these tables and the results page
from `results/`. Runs with other questions, settings or data (by the checksum that `fab-load`
saved) can't share a table. Each hardware and software set-up has its own.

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
