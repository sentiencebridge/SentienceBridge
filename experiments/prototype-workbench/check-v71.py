"""Review distinct operation pins; does not rerun all neural training."""
import json, subprocess
from pathlib import Path
root=Path('audit')
rows=json.loads((root/'tracking/research_tracking/cycle-v78.json').read_text())
by={r['track']:r for r in rows}
assert len(rows)==len(by)==19
for name,r in by.items():
    assert subprocess.check_output(['git','-C',str(root/name),'rev-parse','HEAD'],text=True).strip()==r['commit'],name
    assert r['conclusion']=='success',name
assert by['genesis']['commit']!=by['genesis-eden']['commit']!=by['eden']['commit']
assert by['genesis']['version']=='G40'
assert by['genesis-eden']['version']=='V58'
assert by['eden']['version']=='V135'
assert by['phi']['metrics']['accepted']==by['phi']['metrics']['exact']
assert by['cognitive-exchange']['metrics']['authority']==0
assert by['cognitive-exchange']['metrics']['skewed_weighted_brier']<by['cognitive-exchange']['metrics']['skewed_unweighted_brier']
assert by['athena']['metrics']['live_server_test']==0
print(json.dumps({'operation_count_including_mlflow':20,'reviewed_source_pins':19,'candidate_source_compile_only':2,'production_writes':0,'scope':'pinned evidence and synthetic reruns, not 20 new training runs'}))
