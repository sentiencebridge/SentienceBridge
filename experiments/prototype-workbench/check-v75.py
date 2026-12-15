"""Verify actual GitHub run metadata against the 19 reviewed evidence records.
Does not re-run training, promote candidates or alter production."""
import json,os,urllib.request,time
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v82.json').read_text())
assert len(rows)==len({r['track'] for r in rows})==19
base='https://api.github.com/repos/sentiencebridge/SentienceBridge'
def get(path):
 req=urllib.request.Request(base+path,headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
 with urllib.request.urlopen(req,timeout=20) as res:return json.load(res)
for row in rows:
 run=get('/actions/runs/'+str(row['source_run']))
 assert run['head_sha']==row['commit'] and run['status']=='completed' and run['conclusion']==row['conclusion'],row['track']
 print(json.dumps({'track':row['track'],'version':row['version'],'run':row['source_run'],'verified_commit':row['commit'],'conclusion':run['conclusion']}),flush=True)
by={r['track']:r for r in rows}
assert len({by[k]['commit'] for k in ('genesis','genesis-eden','eden')})==3
assert by['genesis']['metrics']['updates_actual']==200
assert by['eden']['metrics']['present']==by['eden']['metrics']['hard_correct']
assert by['genesis-eden']['metrics']['control_write']==by['genesis-eden']['metrics']['candidate_write']
assert by['genesis-eden']['metrics']['candidate_write_brier']<by['genesis-eden']['metrics']['control_write_brier']
assert by['kronos']['metrics']['scheduled_roles']>by['kronos']['metrics']['control_roles']
assert by['phi']['metrics']['exact']==765
assert by['eden']['metrics']['soft_correct']>by['eden']['metrics']['control_soft_correct']
assert by['cognitive-exchange']['metrics']['stable_gate']>by['cognitive-exchange']['metrics']['stable_fixed']
assert by['integrated-reasoning']['metrics']['confirmed']==0
assert by['athena']['metrics']['live_server_test']==0
print(json.dumps({'protocol':'workbench-v75','reviewed_runtime_pins':19,'production_writes':0,'scope':'run metadata and evidence assertions; no new model training'}),flush=True)
