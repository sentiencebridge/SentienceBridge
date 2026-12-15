"""Read-only verification of V96 evidence pins; no model promotion."""
import json,os,urllib.request
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v96.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
for r in rows:
 req=urllib.request.Request(base+'/actions/runs/'+str(r['source_run']),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:run=json.load(f)
 assert run['head_sha']==r['commit'] and run['status']=='completed' and run['conclusion']==r['conclusion'],r['track']
 print(json.dumps({'track':r['track'],'version':r['version'],'run':r['source_run'],'verified_commit':r['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r['metrics'] for r in rows}
assert by['genesis']['retrieval_exact']>by['genesis']['plain_exact']
assert by['genesis']['paired_exact']<by['genesis']['retrieval_exact']
assert by['eden']['adaptive_correct']==8940 and by['eden']['adaptive_false_accept']==0
assert by['eden']['adaptive_presence_brier']<by['eden']['learned_presence_brier']
assert by['genesis-eden']['strong_write']>by['genesis-eden']['control_write']
assert by['phi']['expanded_supported_exact']==240
for host in ('omega','kronos'):
 assert by[host]['recurrence_phi_brier']==0 and by[host]['recurrence_phi_exact']==48
 assert by[host]['recurrence_separate_task']==1 and by[host]['recurrence_unsupported_rejected']==16
assert by['hestia']['observation_limit']==144
assert by['athena']['staging_browser_pass']==1
assert by['integrated-reasoning']['confirmed']==0
print(json.dumps({'protocol':'workbench-v90','reviewed_runtime_pins':19,'production_writes':0}))
