#!/bin/sh
# Generate synthetic patients with a pinned Synthea release, in a pinned Java container.
# usage: scripts/generate_synthea.sh <synthea-with-dependencies.jar> <output folder>
# Needs Docker. The container has no network access and can only write to the output folder.
set -eu
unset CDPATH # with it set, `cd` can print a path or change to another folder

JAR_SHA256=ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1 # Synthea v4.0.0
JAVA_IMAGE=eclipse-temurin:17-jre@sha256:541b08fc7f494edf14e436ff6bfb55767e4a115c87bfc547b8c5de957b58737f
POPULATION=100
SEED=42
# Synthea simulates up to this date. Without a fixed date, the records change from day to day.
DATE=20261101
# By default, Synthea uses one thread per processor. One thread doesn't depend on the machine.
THREADS=1
# What the benchmark's tools read (patients, observations, conditions, medication requests and
# allergies), what those refer to (encounters and medications), and the hospitals and
# practitioners. Synthea's other types, such as claims and reports, are most of its output.
RESOURCES=Patient,Observation,Condition,MedicationRequest,AllergyIntolerance
RESOURCES=$RESOURCES,Encounter,Medication,Organization,Location,Practitioner

[ $# -eq 2 ] || { sed -n '2,4p' "$0"; exit 2; }
[ -f "$1" ] || { echo "no such file: $1" >&2; exit 2; }
mkdir -p "$2"
[ -z "$(ls "$2")" ] || { echo "$2 is not empty; choose a new folder" >&2; exit 2; }
if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum "$1"); else sum=$(shasum -a 256 "$1"); fi
[ "${sum%% *}" = "$JAR_SHA256" ] || { echo "$1 is not Synthea v4.0.0" >&2; exit 1; }
jar=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
out=$(cd "$2" && pwd)
case "$jar$out" in *,*) echo "paths with commas don't work with docker --mount" >&2; exit 2 ;; esac

docker run --rm --network none --memory 3g --read-only --tmpfs /tmp --workdir /tmp \
	--user "$(id -u):$(id -g)" \
	--mount "type=bind,source=$jar,target=/synthea.jar,readonly" \
	--mount "type=bind,source=$out,target=/out" \
	"$JAVA_IMAGE" java -Xmx2g -jar /synthea.jar \
	-p "$POPULATION" -s "$SEED" -cs "$SEED" -r "$DATE" -e "$DATE" \
	--generate.thread_pool_size="$THREADS" \
	--exporter.baseDirectory=/out \
	--exporter.fhir.export=true --exporter.fhir.transaction_bundle=true \
	--exporter.fhir.included_resources="$RESOURCES" \
	--exporter.hospital.fhir.export=true --exporter.practitioner.fhir.export=true
