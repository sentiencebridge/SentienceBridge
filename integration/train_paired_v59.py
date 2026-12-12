"""Score fixed candidate assessment phrases with frozen model, not an answer oracle."""
import json,sys,random,math,copy
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import project,short_answer,batch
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
            third=sorted([(score(project(r,'packet',9),a),a) for a in candidates],reverse=True)
            records.append(dict(root=r['root'],expected=t,raw=raw,ranked=scores[0][1],margin=min(scores[0][0]-scores[1][0],second[0][0]-second[1][0],third[0][0]-third[1][0]),agree=scores[0][1]==second[0][1]==third[0][1]))
        return records
    # Training-root only paired intervention, matched steps and examples.
    def alter(r):
        z=copy.deepcopy(r);z['context']['assessment']='provenance-undetermined' if r['context']['assessment']!='provenance-undetermined' else 'provisionally-supported';return z
    initial={k:v.detach().clone() for k,v in m.state_dict().items()}
    def train_arm(arm):
        m.load_state_dict(initial);m.train();rng=random.Random(5901);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
        for step in range(60):
            chosen=rng.sample(train,4);items=[]
            for r in chosen:
                items.append((project(r,'packet',rng.randrange(8)),short_answer(r)))
                z=alter(r) if arm=='paired' else r
                items.append((project(z,'packet',rng.randrange(8)),short_answer(z)))
            x,y=batch(items,tok,m.config.context);_,loss=m(x,y);assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        m.eval()
    def summary(rs):
        accepted=[r for r in rs if r['agree'] and r['margin']>=2]
        return dict(total=len(rs),ranked=sum(r['ranked']==r['expected'] for r in rs),accepted=len(accepted),correct=sum(r['ranked']==r['expected'] for r in accepted))
    # Smaller, fixed diagnostic sample; prior test roots already inspected.
    held_rows=random.Random(5902).sample(test,48)
    for arm in ('baseline','control','paired'):
        if arm!='baseline':train_arm(arm)
        held=evalrows(held_rows,(8,));changed=evalrows([alter(r) for r in held_rows],(8,))
        print(json.dumps(dict(protocol='integration-paired-v59',arm=arm,original=summary(held),counterfactual=summary(changed),both_correct=sum(a['ranked']==a['expected'] and b['ranked']==b['expected'] for a,b in zip(held,changed)),caveat='Synthetic packet field changes, not evidence truth; matched batches but not exact token counts. Historical test roots. No deployment or reciprocal learning.')),flush=True)
        if arm!='baseline':torch.save(dict(ck,model=m.state_dict()),out/(arm+'.pt'))

if __name__=='__main__':main(*sys.argv[1:])
