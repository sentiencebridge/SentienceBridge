"""Read-only verification of V89 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v89.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['permuted_locations']==by['genesis']['control']
assert by['eden']['robust_false_accept']==0 and by['eden']['false_accept']==459 and by['eden']['robust_rejected_present']==727
assert by['genesis-eden']['candidate_write']<by['genesis-eden']['control_write']
assert by['phi']['modulus']==101 and by['phi']['family_exact']==576 and by['phi']['wrong_accepted']==0
assert by['kronos']['length_balanced_exact']<by['kronos']['control_exact']
assert by['kronos']['length_balanced_brier']<by['kronos']['control_brier']
assert by['integrated-reasoning']['confirmed']==0 and by['athena']['live_server_test']==0
assert by['ashgrove']['live_health_feedback_pass']==1
print(json.dumps({'protocol':'workbench-v82','reviewed_runtime_pins':19,'production_writes':0}))
