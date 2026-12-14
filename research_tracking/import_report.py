"""Explicit adapters for reviewed historical report formats; no raw text persisted."""
import argparse
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from contextlib import closing

from track import track, validate

GENESIS_SUITES = ("short", "length", "phrasing", "two_objects")
POLICIES = ("active", "relational", "matched-coarse", "coarse-gated", "coarse", "action")


def counts(correct, total):
    if type(correct) is not int or type(total) is not int or not 0 <= correct <= total or not 0 < total <= 10**9:
        raise ValueError("Invalid benchmark counts")
    return correct, total, correct / total


def normalize(report, *, format, version, commit, benchmark_sha256, seed, variant, phase):
    metrics = {}
    if phase not in ("test", "validation"):
        raise ValueError("Explicit phase required")
    if format == "genesis-v46":
        if variant not in ("control", "relation_prefix"):
            raise ValueError("Unknown Genesis variant")
        name = "genesis-eden"
        for suite in GENESIS_SUITES:
            row = report[suite]
            c, t, a = counts(row["correct"], row["total"])
            prefix = f"{variant}_{phase}_{suite}"
            metrics.update({prefix+"_correct":c, prefix+"_total":t, prefix+"_accuracy":a})
    elif format == "relational-action-v1":
        if phase != "test" or variant not in POLICIES:
            raise ValueError("Unknown evaluation policy or phase")
        name = "cognitive-lab"
        row = report["overall"][variant]
        c, t, a = counts(row["correct"], row["total"])
        metrics.update(correct=c, total=t, accuracy=a)
        # Encode the allowlisted policy in the metric key to avoid pooling variants.
        metrics = {variant.replace("-", "_")+"_"+key: val for key,val in metrics.items()}
    else:
        raise ValueError("Unknown report format")
    return validate(dict(track=name, version=version, commit=commit,
                         benchmark_sha256=benchmark_sha256, seed=seed, metrics=metrics))


def backup(directory, destination):
    source = Path(directory).resolve() / "mlflow.db"
    dest = Path(destination).resolve()
    if not source.is_file() or dest == source or dest.exists():
        raise ValueError("Source must exist and destination must be new")
    fd, tmp = tempfile.mkstemp(prefix=".tracking-", dir=dest.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(source.as_uri()+"?mode=ro", uri=True)) as a, closing(sqlite3.connect(tmp)) as b:
            a.backup(b)
            if b.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup integrity failure")
        os.link(tmp, dest)  # atomic, never overwrite existing backup
    finally:
        os.unlink(tmp)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("report", type=Path)
    for name in ("format", "version", "commit", "benchmark-sha256", "variant", "phase"):
        imp.add_argument("--"+name, required=True)
    imp.add_argument("--seed", type=int, required=True)
    imp.add_argument("--directory", type=Path, required=True)
    back = sub.add_parser("backup")
    back.add_argument("--directory", type=Path, required=True)
    back.add_argument("--destination", type=Path, required=True)
    args = vars(parser.parse_args())
    if args.pop("command") == "backup":
        print(backup(**args))
        return
    directory = args.pop("directory")
    report = args.pop("report")
    if report.stat().st_size > 8*1024*1024:
        parser.error("Report too large")
    print(track(normalize(json.loads(report.read_text(encoding="utf-8")), **args), directory))


if __name__ == "__main__":
    main()
