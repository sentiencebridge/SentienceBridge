"""Read-only verification of V85 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v85.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['eden']['accepted_correct']==by['eden']['alias_present'] and by['eden']['false_accept']==0
assert by['genesis']['hard_replay']>by['genesis']['control']
assert by['genesis-eden']['seed2_candidate']<by['genesis-eden']['seed2_control']
assert by['phi']['two_corrupt_exact']==256
assert by['cognitive-exchange']['reversal_multi']<by['cognitive-exchange']['reversal_single']
assert by['integrated-reasoning']['confirmed']==0 and by['athena']['live_server_test']==0
print(json.dumps({'protocol':'workbench-v78','reviewed_runtime_pins':19,'production_writes':0}))
