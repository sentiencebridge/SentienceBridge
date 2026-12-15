"""Read-only verification of V93 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v93.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['retrieval_exact']<by['genesis']['plain_exact']
assert by['eden']['bilinear_brier']<by['eden']['additive_brier']
assert by['phi']['expanded_supported_exact']==192 and by['phi']['wrong_accepted']==0
assert by['omega']['improved_conditions']==16
assert by['kronos']['fused_brier']<by['kronos']['base_brier']
assert by['neural-core']['exact']==660 and by['neural-core']['failed_attempt']==49618690814
assert by['integrated-reasoning']['confirmed']==0
print(json.dumps({'protocol':'workbench-v87','reviewed_runtime_pins':19,'production_writes':0}))
