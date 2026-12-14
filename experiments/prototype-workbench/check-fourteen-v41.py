"""Verify actual checked-out revisions against reviewed outcomes; no promotion."""
import json
import subprocess
import sys
from pathlib import Path
root=Path(sys.argv[1])
rows=json.loads((root/"cycle-v47.json").read_text())
by={r["track"]:r for r in rows}
assert len(rows)==len(by)==14
mapping={"cognitive-lab":"cognitive","ethos":"ethos","enterprise-inventory":"inventory","signal-garden":"signal","athena":"athena","ashgrove":"ashgrove","prometheus":"search","omega":"omega","atlas":"atlas","integrated-reasoning":"atlas","genesis-eden":"language","neural-core":"memory","kronos":"kronos"}
def verify(records,read_head):
 for name,path in mapping.items():
  if records[name]["commit"]!=read_head(path):raise ValueError("pin mismatch: "+name)
def actual(path):
 return subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()
verify(by,actual)
bad=dict(by);bad["kronos"]=dict(by["kronos"],commit="0"*40)
try:verify(bad,actual)
except ValueError as e:assert str(e)=="pin mismatch: kronos"
else:raise AssertionError("tampered pin accepted")
previous={r["track"]:r for r in json.loads((root/"cycle-v46.json").read_text())}
assert previous["kronos"]["conclusion"]=="failure"
assert by["kronos"]["conclusion"]=="success"
assert by["kronos"]["metrics"]["strict_accepted"]==0
assert by["kronos"]["metrics"]["hybrid_correct"]==182
p=json.loads((root/"genesis-champion.json").read_text())
assert p["champion"]["version"]=="V23"
assert p["candidates"][0]["version"]=="V29"
assert p["candidates"][0]["status"]=="independent-validation-required"
assert by["genesis-eden"]["metrics"]["fresh_candidate_correct"]==30
print(json.dumps({"tracks":len(by),"verified_runtime_pins":len(mapping),"tampered_pin_rejected":1,"failed_kronos_preserved":1,"champion_preserved":1}))
