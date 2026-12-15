"""Verify actual GitHub run metadata against the 19 reviewed evidence records.
Does not re-run training, promote candidates or alter production."""
import json,os,urllib.request,time
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v81.json').read_text())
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
assert by['genesis-eden']['metrics']['last_token_write']>by['genesis-eden']['metrics']['attention_write']
assert by['kronos']['metrics']['scheduled_roles']>by['kronos']['metrics']['control_roles']
assert by['phi']['metrics']['exact']==512
assert by['athena']['metrics']['live_server_test']==0
print(json.dumps({'protocol':'workbench-v74','reviewed_runtime_pins':19,'production_writes':0,'scope':'run metadata and evidence assertions; no new model training'}),flush=True)
