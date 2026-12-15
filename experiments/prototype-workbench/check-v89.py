"""Read-only verification of V95 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v95.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['query_anchor_exact']<by['genesis']['plain_exact']
assert by['eden']['learned_presence_brier']<by['eden']['fixed_presence_brier']
assert by['eden']['learned_correct']<by['eden']['fixed_correct']
assert by['genesis-eden']['candidate_write']>by['genesis-eden']['control_write']
assert by['phi']['expanded_supported_exact']==240
assert by['omega']['eden_noisy_exact_histories']==4096
assert by['kronos']['phi_sampling_brier']<by['kronos']['base_brier']
assert by['kronos']['sampling_controls_equal']==1 and by['kronos']['phi_recurrence_native']==0
assert by['ashgrove']['checkpoint_availability_ux_pass']==1
assert by['integrated-reasoning']['confirmed']==0
print(json.dumps({'protocol':'workbench-v89','reviewed_runtime_pins':19,'production_writes':0}))
