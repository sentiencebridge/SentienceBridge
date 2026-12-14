"""Offline Workbench evidence wiring check; no production integration."""
import json
from pathlib import Path
import sys
root=Path(sys.argv[1])
rows=json.loads((root/"cycle-v45.json").read_text())
by={r["track"]:r for r in rows}
assert len(rows)==len(by)==14
assert by["kronos"]["commit"]=="49605c8dd392388e8799673d4f105c03ab3e9357"
assert by["kronos"]["metrics"]["strict_accepted"]==0
assert by["kronos"]["metrics"]["matched_retry_correct"]==74
champion=json.loads((root/"genesis-champion.json").read_text())
assert champion["champion"]["version"]=="V23"
assert by["genesis-eden"]["version"]=="V28"
assert by["genesis-eden"]["metrics"]["retention_correct"]<champion["champion"]["retention_correct"]
assert any(x["version"]=="V28" for x in champion["rejected"])
assert all(r["conclusion"]=="success" for r in rows)
print(json.dumps({"tracks":len(by),"kronos_v2_record":1,"negative_genesis_preserved":1,"strict_abstention_preserved":1}))
