"""Score fixed candidate assessment phrases with frozen model, not an answer oracle."""
import json,sys,random
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import project,short_answer
from cognitive_prompt_v3 import STATUS
def main(root,tokroot,out):
    root,tokroot,out=map(Path,(root,tokroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    train=[r for r in rows if r['split']=='train32' and r['intent']=='assessment'];test=[r for r in rows if r['split']=='test32' and r['intent']=='assessment']
    assert not {r['root'] for r in train}&{r['root'] for r in test}
    candidates=['The claim is '+s+'.' for s in STATUS.values()]
    @torch.no_grad()
    def score(p,a):
        ids=tok.encode(p).ids;full=tok.encode(p+' '+a+' <end>').ids
        assert full[:len(ids)]==ids and len(full)<=m.config.context
        lp,_=m(torch.tensor([full[:-1]]))
        vals=lp[0,len(ids)-1:, :].gather(-1,torch.tensor(full[len(ids):]).unsqueeze(-1)).squeeze(-1)
        return [float(vals.mean()),float(vals.sum())]
    methods=('mean','sum','debiased_mean','debiased_sum')
    def evalrows(rs,variants):
        records=[]
        for r in rs:
          for v in variants:
            p=project(r,'packet',v);t=short_answer(r);raw=answer(m,tok,p,max_tokens=min(32,m.config.context-len(tok.encode(p).ids)))
            # Content-free prefix retains question wording, removes all evidence and status.
            empty='Human: N/A\nHuman: <query_start>'+p.split('<query_start>',1)[1]
            s=[score(p,a) for a in candidates];bias=[score(empty,a) for a in candidates]
            rank={}
            for i,k in enumerate(methods):
                j=i%2;values=[(s[n][j]-(bias[n][j] if i>=2 else 0),a) for n,a in enumerate(candidates)]
                values.sort(reverse=True);rank[k]=dict(answer=values[0][1],margin=values[0][0]-values[1][0])
            records.append(dict(root=r['root'],expected=t,raw=raw,rank=rank))
        return records
    rng=random.Random(5219);cal=evalrows(rng.sample(train,min(48,len(train))),(7,));held=evalrows(rng.sample(test,min(48,len(test))),(8,10))
    def report(rs,method,threshold):
        accept=[r for r in rs if r['rank'][method]['margin']>=threshold]
        return dict(total=len(rs),greedy=sum(r['raw'].casefold()==r['expected'].casefold() for r in rs),ranked=sum(r['rank'][method]['answer']==r['expected'] for r in rs),accepted=len(accept),correct=sum(r['rank'][method]['answer']==r['expected'] for r in accept))
    thresholds=[0,.05,.1,.2,.4,.8,1.6,3.2]
    # Choose by calibration only, maximize coverage at >=95% empirical accuracy.
    eligible=[]
    for method in methods:
        for t in thresholds:
            x=report(cal,method,t)
            if x['accepted']>=12 and x['correct']/x['accepted']>=.95:eligible.append((x['accepted'],x['correct'],-t,method))
    selected=max(eligible) if eligible else None
    method,t=(selected[3],-selected[2]) if selected else ('mean',None)
    print(json.dumps(dict(protocol='integration-calibration-v53',calibration={k:report(cal,k,0) for k in methods},held_full={k:report(held,k,0) for k in methods},selected_method=method,threshold=t,held=report(held,method,t if t is not None else float('inf')),caveat='Fixed candidates, content-free likelihood subtraction, calibration on training roots; test roots previously inspected. Empirical target not a statistical guarantee. Frozen model, no reciprocal learning.'),allow_nan=False),flush=True)
    (out/'records.json').write_text(json.dumps(dict(calibration=cal,held=held)))
if __name__=='__main__':main(*sys.argv[1:])
