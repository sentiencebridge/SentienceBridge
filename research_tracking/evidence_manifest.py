"""Build and verify a deterministic digest manifest for reviewed evidence snapshots."""
import hashlib
import json
from pathlib import Path
from cycle_evidence import validate_snapshot

def manifest(paths):
    if not 1<=len(paths)<=100:
        raise ValueError("invalid snapshot count")
    records={}
    for name in paths:
        path=Path(name)
        if path.name in records or path.stat().st_size>65536:
            raise ValueError("duplicate filename or oversized snapshot")
        raw=path.read_bytes()
        validate_snapshot(json.loads(raw))
        records[path.name]=hashlib.sha256(raw).hexdigest()
    return dict(sorted(records.items()))

def verify(paths, expected):
    if manifest(paths)!=expected:
        raise ValueError("snapshot digest mismatch")
    return True
