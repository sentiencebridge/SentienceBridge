"""Read-only verification of V90 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v90.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['varied_updates']>by['genesis']['control']
assert by['eden']['noise_trained_robust_correct']>by['eden']['clean_trained_robust_correct'] and by['eden']['noise_trained_robust_false_accept']==0
assert by['eden']['clean_calibration_candidate_false_accept']>by['eden']['clean_calibration_control_false_accept']
assert by['genesis-eden']['candidate_write']==by['genesis-eden']['control_write'] and by['genesis-eden']['brier_improved']==5
assert by['phi']['family_exact']==768 and by['phi']['sextic_rejected']==96 and by['phi']['wrong_accepted']==0
assert by['kronos']['endpoint_emphasis_exact']>by['kronos']['control_exact'] and by['kronos']['accuracy_seeds_regressed']==1
assert by['integrated-reasoning']['confirmed']==0 and by['athena']['live_server_test']==0
assert by['ashgrove']['live_mana_feedback_pass']==1
print(json.dumps({'protocol':'workbench-v83','reviewed_runtime_pins':19,'production_writes':0}))
