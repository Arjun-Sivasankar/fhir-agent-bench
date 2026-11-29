"""Loading Synthea bundles, against a fake FHIR server (no Docker, no network)."""

import json
import os
import subprocess
from pathlib import Path

import httpx
import pytest

from fhir_agent_bench.load import LoadError, bundle_files, load, main

ROOT = Path(__file__).resolve().parents[1]


def bundle(*types: str, kind: str = "transaction") -> dict:
    return {
        "resourceType": "Bundle",
        "type": kind,
        "entry": [{"resource": {"resourceType": t}} for t in types],
    }


class FakeServer:
    """Accepts transactions. `status(resource_type)` gives each entry's response status."""

    def __init__(self, status=lambda t: "201 Created", patients=0, fhir="4.0.1", http_status=200):
        self.status, self.patients, self.fhir = status, patients, fhir
        self.http_status = http_status
        self.existing: dict[str, int] = {}
        self.posted: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/fhir").strip("/")
        if path == "metadata":
            software = {"name": "Fake", "version": "1"}
            return httpx.Response(200, json={"fhirVersion": self.fhir, "software": software})
        if request.method == "GET":
            assert request.headers["Cache-Control"] == "no-cache"  # no reused HAPI searches
            total = self.patients if path == "Patient" else self.existing.get(path, 0)
            return httpx.Response(200, json={"total": total})
        assert request.method == "POST" and path == ""
        types = [e["resource"]["resourceType"] for e in json.loads(request.content)["entry"]]
        self.posted.append(types)
        statuses = [self.status(t) for t in types]
        created = [s.startswith("201") for s in statuses]
        self.patients += sum(c and t == "Patient" for c, t in zip(created, types, strict=True))
        entries = [{"response": {"status": s}} for s in statuses]
        return httpx.Response(self.http_status, json={"entry": entries})

    def client(self) -> httpx.Client:
        return httpx.Client(base_url="http://test/fhir/", transport=httpx.MockTransport(self))


@pytest.fixture
def folder(tmp_path):
    files = {
        "Abe1_Ziemann2.json": bundle("Patient", "Observation", "Condition"),
        # Synthea v4.0.0 writes these two as batches
        "practitionerInformation1.json": bundle("Practitioner", kind="batch"),
        "hospitalInformation1.json": bundle("Organization", "Location", kind="batch"),
        "Zoe3_Abbott4.json": bundle("Patient", "Observation"),
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data))
    (tmp_path / "._Abe1_Ziemann2.json").write_bytes(b"\x00\x05\x16\x07")  # macOS on exFAT
    return tmp_path


def test_hospitals_then_practitioners_then_patients(folder):
    assert [p.name for p in bundle_files(folder)] == [
        "hospitalInformation1.json",
        "practitionerInformation1.json",
        "Abe1_Ziemann2.json",
        "Zoe3_Abbott4.json",
    ]


@pytest.mark.parametrize("prefix", ["hospitalInformation", "practitionerInformation"])
def test_missing_hospital_or_practitioner_bundle(folder, prefix):
    next(folder.glob(f"{prefix}*")).unlink()
    with pytest.raises(LoadError, match=prefix):
        bundle_files(folder)


def test_a_folder_without_patients_is_refused(folder):
    for path in [*folder.glob("Abe1*"), *folder.glob("Zoe3*")]:
        path.unlink()
    with pytest.raises(LoadError, match="no patient bundles"):
        bundle_files(folder)


@pytest.mark.parametrize(
    ("types", "status", "created"),
    [
        (["Observation"], "201 Created", 0),
        (["Patient", "Patient"], "201 Created", 2),
        (["Patient", "Observation"], "200 OK", 0),  # matched a patient that was already there
    ],
    ids=["no-patient", "two-patients", "existing-patient"],
)
def test_each_patient_bundle_must_create_one_patient(folder, types, status, created):
    (folder / "Abe1_Ziemann2.json").write_text(json.dumps(bundle(*types)))
    server = FakeServer(status=lambda t: status if t == "Patient" else "201 Created")
    with pytest.raises(LoadError, match=f"Abe1_Ziemann2.json created {created} patients, not 1"):
        load(server.client(), bundle_files(folder), log=lambda m: None)


def test_another_number_of_patient_bundles_is_refused_before_loading(folder):
    server = FakeServer()
    with pytest.raises(LoadError, match="expected 3 patient bundles, but found 2"):
        load(server.client(), bundle_files(folder), log=lambda m: None, expect_patients=3)
    assert server.posted == []
    out = load(server.client(), bundle_files(folder), log=lambda m: None, expect_patients=2)
    assert out["patients"] == 2


def test_load_counts_what_was_created(folder):
    server = FakeServer()
    out = load(server.client(), bundle_files(folder), log=lambda m: None)
    assert server.posted[0] == ["Organization", "Location"]  # hospitals first
    assert (out["bundles"], out["patients"]) == (4, 2)
    assert out["created"] == {
        "Condition": 1,
        "Location": 1,
        "Observation": 2,
        "Organization": 1,
        "Patient": 2,
        "Practitioner": 1,
    }
    assert out["server_software"] == {"name": "Fake", "version": "1"}


def test_resources_that_already_exist_are_not_counted(folder):
    server = FakeServer(status=lambda t: "200 OK" if t == "Location" else "201 Created")
    out = load(server.client(), bundle_files(folder), log=lambda m: None)
    assert "Location" not in out["created"]


def test_checksum_changes_with_the_data(folder):
    def checksum():
        files = bundle_files(folder)
        return load(FakeServer().client(), files, log=lambda m: None)["bundles_sha256"]

    before = checksum()
    assert checksum() == before
    (folder / "Zoe3_Abbott4.json").write_text(json.dumps(bundle("Patient")))
    assert checksum() != before


@pytest.mark.parametrize(
    ("server", "message"),
    [
        (FakeServer(patients=3), "already has 3 Patient resources"),
        (FakeServer(fhir="5.0.0"), "FHIR 5.0.0, not R4"),
        (FakeServer(http_status=400), "hospitalInformation1.json: HTTP 400"),
        (
            FakeServer(status=lambda t: "422 Bad" if t == "Condition" else "201 Created"),
            "Abe1_Ziemann2.json: 3 of 3 entries answered, .*422 Bad",
        ),
    ],
    ids=["not-empty", "wrong-fhir-version", "rejected", "failed-entry"],
)
def test_load_stops_on_problems(folder, server, message):
    with pytest.raises(LoadError, match=message):
        load(server.client(), bundle_files(folder), log=lambda m: None)


@pytest.mark.parametrize("resource", ["Organization", "Location", "Practitioner"])
def test_a_partly_loaded_server_is_refused(folder, resource):
    server = FakeServer()
    server.existing[resource] = 5
    with pytest.raises(LoadError, match=f"already has 5 {resource}"):
        load(server.client(), bundle_files(folder), log=lambda m: None)
    assert server.posted == []


def test_load_stops_if_the_server_has_another_patient_count(folder):
    server = FakeServer()

    def loses_a_patient(request):
        response = server(request)
        if request.method == "POST":
            server.patients = min(server.patients, 1)
        return response

    http = httpx.Client(
        base_url="http://test/fhir/", transport=httpx.MockTransport(loses_a_patient)
    )
    with pytest.raises(LoadError, match="loaded 2 patients, but the server has 1"):
        load(http, bundle_files(folder), log=lambda m: None)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Zoe3_Abbott4.json", "batch"),  # could be saved in part
        ("Zoe3_Abbott4.json", "collection"),
        ("hospitalInformation1.json", "collection"),
    ],
)
def test_other_bundle_types_are_refused(folder, name, kind):
    (folder / name).write_text(json.dumps(bundle("Patient", kind=kind)))
    with pytest.raises(LoadError, match=f"{name} is a {kind} bundle, not a transaction"):
        load(FakeServer().client(), bundle_files(folder), log=lambda m: None)


def test_partly_failed_batch_stops_the_load(folder):
    """The server answers 200 to the batch, but one of its entries failed."""
    server = FakeServer(status=lambda t: "422 Bad" if t == "Location" else "201 Created")
    with pytest.raises(LoadError, match="hospitalInformation1.json: 2 of 2 .*422 Bad"):
        load(server.client(), bundle_files(folder), log=lambda m: None)
    assert len(server.posted) == 1  # nothing after the failed batch


ARGS = ["--synthea", "s", "--server", "h", "--java", "j"]


def test_existing_record_is_never_overwritten(folder, monkeypatch, capsys):
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("contacted the server"))
    out = folder / "record.txt"
    out.write_text("keep")
    with pytest.raises(SystemExit) as e:
        main(["--bundles", str(folder), "--out", str(out), *ARGS])
    assert e.value.code == 2 and "already exists" in capsys.readouterr().err
    assert out.read_text() == "keep"


def test_unexpected_reply_is_a_short_error(folder, monkeypatch):
    def bad_count(request):
        if request.url.path.endswith("metadata"):
            return httpx.Response(200, json={"fhirVersion": "4.0.1"})
        return httpx.Response(200, json={"no": "total"})

    client = httpx.Client
    transport = httpx.MockTransport(bad_count)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=transport, **kw))
    out = folder / "record.txt"
    with pytest.raises(SystemExit, match="fab-load: KeyError"):
        main(["--bundles", str(folder), "--out", str(out), *ARGS])
    assert not out.exists()


def test_compose_publishes_on_localhost_only_and_pins_the_image():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    # everything between these two keys, so another way of writing a port fails too
    (ports,) = text.split("ports:")[1:]
    assert ports.split("environment:")[0].split() == ["-", '"127.0.0.1:8080:8080"']
    (image,) = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("image:")]
    assert "@sha256:" in image
    assert "network_mode" not in text


def test_synthea_script_refuses_another_jar_and_a_used_folder(tmp_path):
    script = str(ROOT / "scripts" / "generate_synthea.sh")
    jar, out = tmp_path / "x.jar", tmp_path / "out"
    jar.write_bytes(b"not synthea")

    def run(*args):
        env = {**os.environ, "CDPATH": str(tmp_path)}
        return subprocess.run(["sh", script, *args], capture_output=True, text=True, env=env)

    assert run().returncode == 2
    wrong = run(str(jar), str(out))
    assert wrong.returncode == 1 and "not Synthea v4.0.0" in wrong.stderr
    (out / "old.json").write_text("{}")
    used = run(str(jar), str(out))
    assert used.returncode == 2 and "not empty" in used.stderr
