"""Matched packet-field augmentation vs original-packet training, no deployed authority."""
import json,sys,random,copy,re
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_continuation_v68 import SpanGateGenesis
from train_packet_handoff_v35 import project,short_answer,batch
from cognitive_prompt_v3 import STATUS
from evaluate_dialogue_greedy import answer
def main(root,tokroot):
    torch.set_num_threads(2);root,tokroot=map(Path,(root,tokroot))
    ck=torch.load(next(root.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    rows=json.loads(next(root.rglob('handoff.json')).read_text())
    train=[r for r in rows if r['split']=='train32' and r['intent']=='assessment']
    replay=[r for r in rows if r['split']=='train32' and r['intent']!='assessment']
    held=[r for r in rows if r['split']=='test32' and r['intent']=='assessment']
    other=[r for r in rows if r['split']=='test32' and r['intent']!='assessment']
    assert not {r['root'] for r in train}&{r['root'] for r in held}
    test=list({r['root']:r for r in held}.values())
    labels=list(STATUS);candidates=['The claim is '+v+'.' for v in STATUS.values()]
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    @torch.no_grad()
    def rank(p):
        ids=tok.encode(p).ids;scores=[]
        for a in candidates:
            full=tok.encode(p+' '+a+'\n<end>').ids
            if full[:len(ids)]!=ids or len(full)>m.config.context:raise ValueError('candidate boundary')
            lp,_=m(torch.tensor([full[:-1]]));v=lp[0,len(ids)-1:,:].gather(-1,torch.tensor(full[len(ids):]).unsqueeze(-1)).squeeze(-1)
            scores.append((float(v.sum()),float(v.mean()),a))
        raw=sorted(scores,key=lambda t:t[0],reverse=True);mean=sorted(scores,key=lambda t:t[1],reverse=True);return raw[0][2],mean[0][2]
    def decode(p):
        return answer(m,tok,p,max_tokens=min(24,m.config.context-len(tok.encode(p).ids)))
    # Frozen checkpoint, historical held roots; no training or operational response selection.
    stats={}
    for name,fn in [('historical',lambda r:project(r,'packet',10)),('fresh_wording',lambda r:re.sub(r'<query_start>.*?<query_end>','<query_start>How would you characterize this evidence?<query_end>',project(r,'packet',0),count=1))]:
        counts={'total':0,'rank':0,'mean_rank':0,'pair_total':0,'rank_both':0,'mean_rank_both':0}
        for r in test:
            p=fn(r);a=short_answer(r);x,g=rank(p);counts['total']+=1;counts['rank']+=x==a;counts['mean_rank']+=g.casefold()==a.casefold()
            for k in labels:
                if k==r['context']['assessment']:continue
                z=copy.deepcopy(r);z['context']['assessment']=k;b=short_answer(z)
                if b==a:continue
                q=fn(z);y,h=rank(q);counts['pair_total']+=1;counts['rank_both']+=x==a and y==b;counts['mean_rank_both']+=g.casefold()==a.casefold() and h.casefold()==b.casefold()
        stats[name]=counts
        print(json.dumps(dict(protocol='integration-v76',condition=name,**counts,authority=False,caveat='Frozen V35 checkpoint; known finite answer vocabulary; summed vs token-mean log likelihood; candidate ranking is constrained, no evidence reasoning or free-generation improvement claim. Synthetic packet assessment substitutions may contradict evidence.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
