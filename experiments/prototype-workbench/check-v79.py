"""Read-only verification of V86 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v86.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['mixed_hard_replay']==by['genesis']['control']
assert by['eden']['accepted_correct']==by['eden']['alias_present'] and by['eden']['false_accept']==0
assert by['genesis-eden']['regressed']==1 and by['genesis-eden']['calibration_improved']==6
assert by['phi']['mixed_rules_rejected']==256
assert by['kronos']['active_exact']<by['kronos']['control_exact']
assert by['integrated-reasoning']['confirmed']==0 and by['athena']['live_server_test']==0
print(json.dumps({'protocol':'workbench-v79','reviewed_runtime_pins':19,'production_writes':0}))
