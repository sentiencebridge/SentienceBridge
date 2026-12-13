"""Frozen confidence audit: choose thresholds using one wording family only."""
import json,sys,unittest,random
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from audit_value_transfer import make_rows
from train_value_alignment import fresh
from audit_position_transfer import reasoning

def stats(rows,key,threshold):
    selected=[r for r in rows if r[key]>=threshold and r['stopped'] and r['answer']]
    return dict(total=len(rows),answered=len(selected),correct=sum(r['correct'] for r in selected),accuracy=sum(r['correct'] for r in selected)/len(selected) if selected else None)
def threshold(rows,key):
    feasible=[]
    for t in sorted({r[key] for r in rows}):
        s=stats(rows,key,t)
        if s['answered']>=10 and s['accuracy']>=.9:feasible.append((s['answered'],t))
    return max(feasible)[1] if feasible else None
class Tests(unittest.TestCase):
    def test_input(self):
        self.assertIn('<query_start>hello<query_end>',format_request('abc','hello'))
        with self.assertRaises(ValueError):format_request('abc','<end>')
    def test_threshold(self):
        rows=[dict(answer='x',stopped=True,correct=True,x=1.)]*10+[dict(answer='y',stopped=True,correct=False,x=0.)]*10
        self.assertEqual(threshold(rows,'x'),1.)
        self.assertIsNone(threshold(rows[10:],'x'))
def main(root,out):
    torch.set_num_threads(2);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=next(root.rglob('tokenizer.json'))
    calibration=[r for r in fresh() if r['suite']=='seen_families' and r['position']==1]
    tests={'shifted_dialogue':[r for r in make_rows() if r['kind'] in ('base','relevant_change')],'reasoning':list(reasoning())}
    for tag in ('control','contextual_query'):
        m,t=load(next(root.rglob(tag+'_contextual_query.pt')),tok)
        def run(rs):
            out=[]
            for r in rs:
                result=generate(m,t,r['prompt'])
                out.append(dict(r,**result,correct=result['answer'].casefold()==r['expected'].casefold()))
            return out
        cal=run(calibration);evaluated={k:run(v) for k,v in tests.items()}
        report={}
        for key in ('mean_logp','min_logp','min_margin'):
            th=threshold(cal,key)
            report[key]=dict(threshold=th,calibration=stats(cal,key,th) if th is not None else None,test={k:stats(v,key,th if th is not None else float('inf')) for k,v in evaluated.items()})
        print(json.dumps(dict(arm=tag,metrics=report,raw={k:sum(r['correct'] for r in v) for k,v in evaluated.items()},examples=evaluated['shifted_dialogue'][:3])),flush=True)
        (out/(tag+'.json')).write_text(json.dumps(dict(calibration=cal,test=evaluated,metrics=report),indent=2))
    print(json.dumps(dict(protocol='genesis-local-chat-confidence-v1',caveat='Calibration and test wording families differ, but both suites were previously examined during development; no independent replication. Thresholds selected per confidence metric on calibration only. No answer correctness guarantee; no public deployment or external model.')),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
