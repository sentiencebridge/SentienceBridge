"""Read-only verification of V91 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v91.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['balanced_updates']<by['genesis']['varied_updates']
assert by['eden']['mixed_noise_correct']<by['eden']['fixed_noise_correct']
assert by['genesis-eden']['improved']==1 and by['genesis-eden']['tied']==5
assert by['phi']['family_exact']==240 and by['phi']['septic_rejected']==24 and by['phi']['wrong_accepted']==0
assert by['kronos']['scheduled_exact']<by['kronos']['control_exact']
assert by['integrated-reasoning']['confirmed']==0 and by['athena']['live_server_test']==0
assert next(r for r in rows if r['track']=='athena')['conclusion']=='failure'
assert by['ashgrove']['live_mana_feedback_pass']==1
print(json.dumps({'protocol':'workbench-v84','reviewed_runtime_pins':19,'production_writes':0}))
