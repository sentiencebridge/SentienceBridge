"""Audit the selective integration registry and outcome source pins, read only."""
import json,os,urllib.request
from pathlib import Path
root=Path('audit/tracking/research_tracking')
registry=json.loads((root/'selective-integration-v1.json').read_text())
outcomes=json.loads((root/'selective-integration-results-v1.json').read_text())
entries=registry['registry']
assert len(entries)==len({r['track'] for r in entries})==20
assert registry['policy']['production_writes']==False and registry['policy']['game_training']==False and registry['policy']['private_memories']==False and registry['policy']['external_authority']==False
assert all(r['route']=='separate_game_no_cognitive_training' for r in entries if r['track'] in ('ashgrove','signal-garden'))
assert outcomes['promotions']==0 and outcomes['production_writes']==0
base='https://api.github.com/repos/sentiencebridge/SentienceBridge/actions/runs/'
def check(run,commit):
 req=urllib.request.Request(base+str(run),headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as f:obj=json.load(f)
 assert obj['head_sha']==commit and obj['status']=='completed' and obj['conclusion']=='success',(run,obj['head_sha'],obj['conclusion'])
for r in entries:check(r['source_run'],r['commit'])
for r in outcomes['results']:check(r['run'],r['commit'])
by={r['track']:r for r in outcomes['results']}
assert by['omega']['fused_brier']<by['omega']['base_brier'] and by['omega']['regressed_conditions']==1
assert by['kronos']['fused_brier']<by['kronos']['base_brier'] and by['kronos']['improved_seeds']==3
assert by['eden']['nonlinear_brier']>by['eden']['additive_brier']
assert by['prometheus']['shrunken_brier']>by['prometheus']['base_brier']
print(json.dumps({'protocol':'workbench-v86-integration-audit','registry_records':len(entries),'candidate_runs':len(outcomes['results']),'promotion':0,'production_writes':0}))
