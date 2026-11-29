"""Load Synthea's FHIR R4 bundles into a FHIR server: `fab-load`.

Patient bundles refer to hospitals and practitioners by identifier, so their bundles are loaded
first. Synthea writes those two as batches and the patients as transactions. A batch can be
saved in part, so every entry of every bundle is checked, and all must succeed. Each patient
bundle must create exactly one patient. A server that already has any of these resources is
refused, because a second load would duplicate patients.
After a failed load, start again with an empty server: part of the data, or a request that
timed out, may have been saved.

    fab-load --bundles <synthea output>/fhir --fhir-url http://127.0.0.1:8080/fhir \\
        --out synthea-output/load.json --synthea "v4.0.0, seed 42" \\
        --java "eclipse-temurin:17-jre@sha256:..." --server "hapiproject/hapi:v8.12.0-2@sha256:..."
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

FIRST = ("hospitalInformation", "practitionerInformation")
MUST_BE_EMPTY = ("Patient", "Organization", "Location", "Practitioner")
FHIR_JSON = "application/fhir+json"


class LoadError(RuntimeError):
    """The server or the bundles can't be used, or an upload failed."""


def bundle_files(folder: Path) -> list[Path]:
    """Hospital bundles, then practitioner bundles, then patients by file name. Skips macOS
    `._*` files, which appear on some external drives."""
    files = [p for p in folder.glob("*.json") if not p.name.startswith("._")]

    def order(path: Path) -> tuple[int, str]:
        rank = next((i for i, x in enumerate(FIRST) if path.name.startswith(x)), len(FIRST))
        return rank, path.name

    files.sort(key=order)
    for prefix in FIRST:
        if not any(p.name.startswith(prefix) for p in files):
            raise LoadError(f"{folder} has no {prefix}*.json bundle")
    if all(p.name.startswith(FIRST) for p in files):
        raise LoadError(f"{folder} has no patient bundles")
    return files


def count(http: httpx.Client, resource: str) -> int:
    # HAPI reuses the result of an identical recent search unless told not to, so without this
    # header a count could be out of date.
    r = http.get(
        resource,
        params={"_summary": "count", "_total": "accurate"},
        headers={"Cache-Control": "no-cache"},
    )
    r.raise_for_status()
    return int(r.json()["total"])


def post_bundle(http: httpx.Client, path: Path) -> Counter:
    """Send one bundle and return how many resources of each type it created. A patient must
    be a transaction, so that it's saved completely or not at all."""
    data = path.read_bytes()
    bundle = json.loads(data)
    kinds = ("transaction", "batch") if path.name.startswith(FIRST) else ("transaction",)
    if bundle.get("type") not in kinds:
        raise LoadError(f"{path.name} is a {bundle.get('type')} bundle, not a {kinds[0]}")
    r = http.post("", content=data, headers={"Content-Type": FHIR_JSON})
    if r.status_code != 200:
        raise LoadError(f"{path.name}: HTTP {r.status_code}: {r.text[:500]}")
    entries = bundle.get("entry", [])
    results = [e.get("response", {}).get("status", "") for e in r.json().get("entry", [])]
    if len(results) != len(entries) or not all(s.startswith("2") for s in results):
        bad = [s for s in results if not s.startswith("2")][:3]
        raise LoadError(f"{path.name}: {len(results)} of {len(entries)} entries answered, {bad}")
    # conditional creates that match an existing resource answer 200 and add nothing
    return Counter(
        e["resource"]["resourceType"]
        for e, status in zip(entries, results, strict=True)
        if status.startswith("201")
    )


def load(
    http: httpx.Client, files: Sequence[Path], log=print, expect_patients: int | None = None
) -> dict:
    """Load all bundles and check the server's patient count. Returns what was loaded.
    `expect_patients` also catches missing patient files, before anything is sent."""
    found = sum(not p.name.startswith(FIRST) for p in files)
    if expect_patients is not None and found != expect_patients:
        raise LoadError(f"expected {expect_patients} patient bundles, but found {found}")
    r = http.get("metadata")
    r.raise_for_status()
    capability = r.json()
    fhir_version = capability.get("fhirVersion", "")
    if not fhir_version.startswith("4.0"):
        raise LoadError(f"the server speaks FHIR {fhir_version or 'unknown'}, not R4")
    for resource in MUST_BE_EMPTY:
        if existing := count(http, resource):
            raise LoadError(
                f"the server already has {existing} {resource} resources; start an empty one"
            )
    created: Counter = Counter()
    checksum = hashlib.sha256()
    start = time.perf_counter()
    for i, path in enumerate(files, 1):
        new = post_bundle(http, path)
        if not path.name.startswith(FIRST) and new["Patient"] != 1:
            raise LoadError(f"{path.name} created {new['Patient']} patients, not 1")
        created += new
        checksum.update(path.name.encode() + b"\0" + path.read_bytes())
        if i % 20 == 0 or i == len(files):
            log(f"{i}/{len(files)} bundles loaded")
    patients = count(http, "Patient")
    if patients != created["Patient"]:
        raise LoadError(f"loaded {created['Patient']} patients, but the server has {patients}")
    return {
        "bundles": len(files),
        "bundles_sha256": checksum.hexdigest(),
        "patients": patients,
        "created": dict(sorted(created.items())),
        "fhir_version": fhir_version,
        "server_software": capability.get("software", {}),
        "load_seconds": round(time.perf_counter() - start, 1),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="fab-load", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bundles", type=Path, required=True, help="Synthea's output/fhir folder")
    ap.add_argument("--fhir-url", default="http://127.0.0.1:8080/fhir")
    ap.add_argument("--out", type=Path, required=True, help="JSON record of the load")
    ap.add_argument("--expect-patients", type=int, help="stop unless there are this many")
    ap.add_argument("--synthea", required=True, help="Synthea release and settings, saved as is")
    ap.add_argument("--server", required=True, help="FHIR server image and version, saved as is")
    ap.add_argument("--java", required=True, help="Java image that ran Synthea, saved as is")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error(f"{args.out} already exists")
    try:
        files = bundle_files(args.bundles)
        with httpx.Client(
            base_url=args.fhir_url.rstrip("/") + "/",
            timeout=300.0,
            headers={"Accept": FHIR_JSON},
        ) as http:
            loaded = load(http, files, expect_patients=args.expect_patients)
    except (LoadError, httpx.HTTPError, ValueError, KeyError) as e:  # also unexpected replies
        raise SystemExit(f"fab-load: {type(e).__name__}: {e}") from e
    record = {
        "synthea": args.synthea,
        "java": args.java,
        "server": args.server,
        **loaded,
        "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
