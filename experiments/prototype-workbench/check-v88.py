"""Read-only verification of V94 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v94.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['retrieval_exact']>by['genesis']['plain_exact']
assert by['genesis']['retrieval_brier']>by['genesis']['plain_brier']
assert by['eden']['cross_brier']>by['eden']['additive_brier']
assert by['genesis-eden']['candidate_write']>by['genesis-eden']['control_write']
assert by['phi']['expanded_supported_exact']==240
assert by['omega']['eden_exact_histories']==4096 and by['omega']['eden_brier']==by['omega']['base_brier']
assert by['kronos']['eden_exact_histories']==900 and by['kronos']['phi_native']==0
assert by['ashgrove']['offline_checkpoint_pass']==1 and by['ashgrove']['autosave_implemented']==0
assert by['integrated-reasoning']['confirmed']==0
print(json.dumps({'protocol':'workbench-v88','reviewed_runtime_pins':19,'production_writes':0}))
