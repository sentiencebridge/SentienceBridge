"""Verify actual GitHub run metadata against the 19 reviewed evidence records.
Does not re-run training, promote candidates or alter production."""
import json,os,urllib.request,time
from pathlib import Path
rows=json.loads(Path('audit/tracking/research_tracking/cycle-v83.json').read_text())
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
assert by['genesis']['metrics']['inversion']<by['genesis']['metrics']['control']
assert by['eden']['metrics']['latest_address']==by['eden']['metrics']['alias_present']
assert by['genesis-eden']['metrics']['cycle_write_brier']>by['genesis-eden']['metrics']['contrastive_write_write_brier']
assert by['kronos']['metrics']['half_endpoint_sequence_exact']>by['kronos']['metrics']['scheduled_role_loss_sequence_exact']
assert by['omega']['metrics']['tempered_brier']<by['omega']['metrics']['sparse_consensus_brier']
assert by['phi']['metrics']['negative_rejected']==512
assert by['athena']['metrics']['live_server_test']==0
assert by['ashgrove']['metrics']['npc_save_browser_pass']==1
print(json.dumps({'protocol':'workbench-v76','reviewed_runtime_pins':19,'production_writes':0}))
