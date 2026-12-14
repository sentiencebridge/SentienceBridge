"""Opt-in, local-only MLflow experiment tracking prototype.
No training, network server, artifact uploads, or private text ingestion.
"""
import argparse
import hashlib
import os
import fcntl
import json
import math
import re
from pathlib import Path

TRACKS = (
    "genesis-eden", "prometheus", "omega", "atlas", "integrated-reasoning",
    "cognitive-lab", "athena", "ethos", "neural-core", "enterprise-inventory",
    "signal-garden", "ashgrove", "workbench", "kronos",
)
METRIC = re.compile(r"[a-z][a-z0-9_]{0,63}")
VERSION = re.compile(r"V[0-9]{1,6}[a-z]?")
SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def validate(record):
    required = {"track", "version", "commit", "benchmark_sha256", "seed", "metrics"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("Unexpected or missing fields")
    if record["track"] not in TRACKS:
        raise ValueError("Unknown track")
    for key, pattern in (("version", VERSION), ("commit", SHA),
                         ("benchmark_sha256", DIGEST)):
        if not isinstance(record[key], str) or not pattern.fullmatch(record[key]):
            raise ValueError("Invalid " + key)
    if type(record["seed"]) is not int or not 0 <= record["seed"] < 2**32:
        raise ValueError("Invalid seed")
    metrics = record["metrics"]
    if not isinstance(metrics, dict) or not 1 <= len(metrics) <= 64:
        raise ValueError("Expected 1-64 numeric metrics")
    for name, value in metrics.items():
        if not isinstance(name, str) or not METRIC.fullmatch(name):
            raise ValueError("Invalid metric name")
        if type(value) not in (int, float) or abs(value) > 1e100 or not math.isfinite(value):
            raise ValueError("Nonfinite or nonnumeric metric")
    return record


def track(record, directory):
    record = validate(record)
    root = Path(directory).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Serialize cooperating local writers; no shared network filesystem support.
    with (root / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _track(record, root)


def _track(record, directory):
    record = validate(record)
    os.environ.setdefault('MLFLOW_ENABLE_TELEMETRY', 'false')
    import mlflow
    from mlflow.tracking import MlflowClient
    root = Path(directory).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    uri = "sqlite:///" + (root / "mlflow.db").as_posix()
    client = MlflowClient(tracking_uri=uri)
    name = "sentiencebridge/" + record["track"]
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        name, artifact_location=(root / "artifacts").as_uri()
    )
    fingerprint = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    existing = client.search_runs([experiment_id], filter_string=f"tags.`sb.record_sha256` = '{fingerprint}' AND attributes.status = 'FINISHED'", max_results=1)
    if existing:
        return existing[0].info.run_id
    run = client.create_run(experiment_id, tags={
        "sb.record_sha256": fingerprint,
        "sb.version": record["version"],
        "sb.commit": record["commit"],
        "sb.benchmark_sha256": record["benchmark_sha256"],
        "sb.mlflow_version": mlflow.__version__,
    })
    run_id = run.info.run_id
    try:
        client.log_param(run_id, "seed", record["seed"])
        for key, value in record["metrics"].items():
            client.log_metric(run_id, key, value)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if args.record.stat().st_size > 32768:
        parser.error("Record too large")
    print(track(json.loads(args.record.read_text(encoding="utf-8")), args.directory))


if __name__ == "__main__":
    main()
