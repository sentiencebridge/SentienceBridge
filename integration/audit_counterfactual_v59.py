"""Frozen V58 model: paired field interventions with correct-both metric and per-label results."""
import sys,json,copy
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from train_packet_handoff_v35 import project,short_answer
from cognitive_prompt_v3 import STATUS
def main(root,tokroot):
    torch.set_num_threads(2);root,tokroot=map(Path,(root,tokroot))
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    test=[r for r in rows if r['split']=='test32' and r['intent']=='assessment']
    candidates=['The claim is '+s+'.' for s in STATUS.values()]
    @torch.no_grad()
    def rank(r,v):
        p=project(r,'packet',v);ids=tok.encode(p).ids
        scores=[]
        for a in candidates:
            full=tok.encode(p+' '+a+' <end>').ids
            assert full[:len(ids)]==ids and len(full)<=m.config.context
            lp,_=m(torch.tensor([full[:-1]]));vals=lp[0,len(ids)-1:,:].gather(-1,torch.tensor(full[len(ids):]).unsqueeze(-1)).squeeze(-1)
            scores.append((float(vals.sum()),a))
        scores.sort(reverse=True);return scores[0][1],scores[0][0]-scores[1][0]
    by={k:dict(total=0,ranked=0,accepted=0,correct_accepted=0,paired_correct=0) for k in STATUS}
    for r in test:
        old=short_answer(r);base=rank(r,8)[0]
        for k in STATUS:
            z=copy.deepcopy(r);z['context']['assessment']=k
            a,margin=rank(z,8);b,m2=rank(z,10);expected=short_answer(z)
            s=by[k];s['total']+=1;s['ranked']+=a==expected;s['paired_correct']+=base==old and a==expected
            if a==b and min(margin,m2)>=2:s['accepted']+=1;s['correct_accepted']+=a==expected
    print(json.dumps(dict(protocol='integration-v59',by_label=by,operational_accepted=0,qualified=False,caveat='All six packet labels crossed with historical test rows; two paraphrases, not directly comparable V58 acceptance; changed assessment is not independent truth. Frozen diagnostic, no production authority.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
