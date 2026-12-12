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
        return float(vals.sum())
    def evalrows(rs,variants):
        records=[]
        for r in rs:
          for v in variants:
            p=project(r,'packet',v);t=short_answer(r);raw=answer(m,tok,p,max_tokens=min(32,m.config.context-len(tok.encode(p).ids)))
            scores=sorted([(score(p,a),a) for a in candidates],reverse=True)
            # Same packet, independent wording; agreement is not proof of accuracy.
            alternate=project(r,'packet',6)
            second=sorted([(score(alternate,a),a) for a in candidates],reverse=True)
            records.append(dict(root=r['root'],expected=t,raw=raw,ranked=scores[0][1],margin=min(scores[0][0]-scores[1][0],second[0][0]-second[1][0]),agree=scores[0][1]==second[0][1]))
        return records
    rng=random.Random(5419);cal=evalrows(rng.sample(train,min(48,len(train))),(7,));held=evalrows(rng.sample(test,min(48,len(test))),(8,10))
    def report(rs,threshold):
        accept=[r for r in rs if r['agree'] and r['margin']>=threshold]
        return dict(total=len(rs),greedy=sum(r['raw'].casefold()==r['expected'].casefold() for r in rs),ranked=sum(r['ranked']==r['expected'] for r in rs),accepted=len(accept),correct=sum(r['ranked']==r['expected'] for r in accept))
    thresholds=[0,.25,.5,1,2,4,8];eligible=[t for t in thresholds if (x:=report(cal,t))['accepted']>=12 and x['correct']/x['accepted']>=.95]
    threshold=min(eligible) if eligible else None
    print(json.dumps(dict(protocol='integration-agreement-v54',calibration=[dict(threshold=t,**report(cal,t)) for t in thresholds],held=report(held,threshold if threshold is not None else float('inf')),threshold=threshold,caveat='Total likelihood with paraphrase agreement and minimum margin. Calibrate threshold on training roots, empirical 95% target, no guarantee. Fixed candidate set; neither wording is independent evidence. Calibration on training roots, repeated test roots. No weight update or autonomous reciprocal learning.'),allow_nan=False),flush=True)
    (out/'records.json').write_text(json.dumps(dict(calibration=cal,held=held)))
if __name__=='__main__':main(*sys.argv[1:])
