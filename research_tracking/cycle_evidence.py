"""Import reviewed CI evidence separately from comparable scientific benchmarks."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path
from track import TRACKS as LEGACY_TRACKS, VERSION, SHA, METRIC, validate
# CI evidence now includes Hestia; preserve all historical snapshot schemas.
TRACKS = LEGACY_TRACKS + ('hestia',)
EXTENDED_TRACKS = TRACKS + ('phi',)
INDEPENDENT_TRACKS = EXTENDED_TRACKS + ('genesis','eden','cognitive-exchange')

def validate_snapshot(rows):
    if not isinstance(rows,list) or len(rows) not in (len(LEGACY_TRACKS)-1,len(LEGACY_TRACKS),len(TRACKS),len(EXTENDED_TRACKS),len(INDEPENDENT_TRACKS)):
        raise ValueError("Expected one reviewed result for each track")
    seen=set()
    for row in rows:
        if not isinstance(row,dict) or set(row)!={"track","version","source_run","commit","metrics","conclusion"}:
            raise ValueError("Unexpected CI fields")
        name=row["track"]
        if name not in INDEPENDENT_TRACKS or name in seen:
            raise ValueError("Unknown or duplicate track")
        seen.add(name)
        if not ((isinstance(row["version"],str) and VERSION.fullmatch(row["version"])) or (name=="genesis" and isinstance(row["version"],str) and __import__("re").fullmatch(r"G[0-9]{1,6}[a-z]?",row["version"]))) or not SHA.fullmatch(row["commit"]):
            raise ValueError("Invalid version or commit")
        if type(row["source_run"]) is not int or not 0<row["source_run"]<10**15:
            raise ValueError("Invalid source run")
        if row["conclusion"] not in ("success","failure","cancelled"):
            raise ValueError("Invalid conclusion")
        if not isinstance(row["metrics"],dict) or len(row["metrics"])>32:
            raise ValueError("Invalid metrics")
        for k,v in row["metrics"].items():
            if not METRIC.fullmatch(k) or k=="ci_success" or type(v) not in (int,float) or abs(v)>1e100 or not math.isfinite(v):
                raise ValueError("Invalid CI metric")
    if seen not in (set(INDEPENDENT_TRACKS),set(EXTENDED_TRACKS),set(TRACKS),set(LEGACY_TRACKS),set(LEGACY_TRACKS)-{"kronos"}):
        raise ValueError("Incomplete track snapshot")
    return rows

def import_snapshot(rows,directory):
    validate_snapshot(rows)
    os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY","false")
    from mlflow.tracking import MlflowClient
    from mlflow.entities import Metric
    root=Path(directory).resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    client=MlflowClient(tracking_uri="sqlite:///"+(root/"mlflow.db").as_posix())
    ids=[]
    with (root/".writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for row in rows:
            name="sentiencebridge/ci-evidence/"+row["track"]
            exp=client.get_experiment_by_name(name)
            eid=exp.experiment_id if exp else client.create_experiment(name,artifact_location=(root/"artifacts").as_uri())
            digest=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            found=client.search_runs([eid],filter_string=f"tags.`sb.record_sha256` = '{digest}' AND attributes.status = 'FINISHED'",max_results=1)
            if found:
                ids.append(found[0].info.run_id)
                continue
            rid=client.create_run(eid,tags={"sb.record_sha256":digest,"sb.version":row["version"],"sb.commit":row["commit"],"sb.source_run":str(row["source_run"]),"sb.conclusion":row["conclusion"],"sb.evidence_kind":"ci_review_not_comparable_benchmark"}).info.run_id
            try:
                stamp=int(time.time()*1000)
                values={"ci_success":int(row["conclusion"]=="success"),**row["metrics"]}
                client.log_batch(rid,metrics=[Metric(k,float(v),stamp,0) for k,v in values.items()])
            except Exception:
                client.set_terminated(rid,status="FAILED")
                raise
            client.set_terminated(rid,status="FINISHED")
            ids.append(rid)
    return ids

def compare(baseline,candidate,rules):
    """Compare normalized scientific records only, using explicit per-metric tolerances."""
    validate(baseline);validate(candidate)
    for field in ("track","benchmark_sha256","seed"):
        if baseline[field]!=candidate[field]:
            raise ValueError("Incompatible "+field)
    if baseline["commit"]==candidate["commit"]:
        raise ValueError("Distinct source commits required")
    if not isinstance(rules,dict) or not rules:
        raise ValueError("Explicit metric rules required")
    result={}
    for key,rule in rules.items():
        if key not in baseline["metrics"] or key not in candidate["metrics"]:
            raise ValueError("Missing required metric")
        direction,tolerance=rule
        if direction not in ("max","min") or type(tolerance) not in (int,float) or not math.isfinite(tolerance) or tolerance<0:
            raise ValueError("Invalid regression rule")
        delta=candidate["metrics"][key]-baseline["metrics"][key]
        result[key]={"delta":delta,"regression":(delta if direction=="max" else -delta)<-tolerance}
    return {"regression":any(x["regression"] for x in result.values()),"metrics":result}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--directory",required=True,type=Path)
    a=parser.parse_args()
    if a.snapshot.stat().st_size>65536:parser.error("Snapshot too large")
    ids=import_snapshot(json.loads(a.snapshot.read_text()),a.directory)
    print(json.dumps({"imported":len(ids),"unique":len(set(ids))}))
