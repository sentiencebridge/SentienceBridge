"""Offline simulator feedback, free-decoding evaluation, isolated weights."""
import json,sys,random,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from cognitive_prompt_v3 import project

def main(root,out,mode):
    assert mode in ('raw','observed')
    torch.set_num_threads(2);torch.manual_seed(4502)
    root,out=map(Path,(root,out))
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('evidence_best.pt')),map_location='cpu',weights_only=True)
    assert ck['projection']=='evidence'
    m=SpanGateGenesis(Config(**ck['config']))
    m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
    m.load_state_dict(ck['model'])
    prompts={r['id']:r for r in json.loads((out/'prompts.json').read_text())}
    labels=json.loads((out/'train.json').read_text())
    assert all(r['id'].startswith('calibration_') and int(r['id'].split('_')[1])%4!=0 for r in labels)
    assert len({r['id'] for r in labels})==len(labels)
    train_ids={r['id'] for r in labels}
    actions=['No check selected.','Check the first report.','Check the second report.']
    def prompt(r,variant=0):
        c=r['context']
        assert set(c)=={'claim','evidence','observations','attestations'}
        base=project(dict(r,context={k:c[k] for k in ('claim','evidence')}),'evidence',variant)
        if mode=='raw':return base
        names={'mem_first':'first','mem_second':'second','mem_base':'base','mem_extra':'extra','mem_independent':'independent'}
        details=[]
        for a in c['attestations']:
            o=next(o for o in c['observations'] if o['id']==a['id'])
            origins=','.join(x.removeprefix('synthetic:') for x in a['witnessOrigins'])
            verified=(o['verifiedOrigin'] or 'none').removeprefix('synthetic:')
            details.append(f"{names[a['id']]} {o['status']} witnesses {origins} verified {verified}.")
        left,right=base.rsplit('\nHuman: ',1)
        return left+' '+' '.join(details)+'\nHuman: '+right
    @torch.no_grad()
    def evaluate(tag):
        m.eval();records=[]
        for key,r in prompts.items():
            if key in train_ids:continue
            p=prompt(r);assert len(tok.encode(p).ids)+32<=m.config.context
            records.append(dict(id=key,actual=answer(m,tok,p,max_tokens=32)))
        (out/(mode+'_'+tag+'.json')).write_text(json.dumps(records,indent=2))
        print(json.dumps(dict(arm=mode+'_'+tag,total=len(records),outputs=collections.Counter(r['actual'] for r in records).most_common(10))),flush=True)
    evaluate('frozen')
    def candidate_scores(row,variant):
        p=tok.encode(prompt(prompts[row['id']],variant)).ids
        sequences=[];targets=[]
        for action in actions:
            a=tok.encode(' '+action+'\n<end>').ids
            f=p+a;assert len(f)<=m.config.context+1
            sequences.append(f[:-1]);targets.append([-100]*(len(p)-1)+a)
        length=max(map(len,sequences))
        x=torch.tensor([s+[0]*(length-len(s)) for s in sequences])
        y=torch.tensor([s+[-100]*(length-len(s)) for s in targets])
        logp,_=m(x)
        return torch.stack([logp[i,y[i]!=-100].gather(1,y[i,y[i]!=-100].unsqueeze(1)).mean() for i in range(3)])
    # Average incompatible simulator labels conditional on the exact visible prompt.
    groups={}
    for row in labels:
        key=prompt(prompts[row['id']])
        groups.setdefault(key,[]).append(row)
    for row in labels:
        members=groups[prompt(prompts[row['id']])]
        row['mean_utilities']=[sum(x['utilities'][i] for x in members)/len(members) for i in range(3)]
    print(json.dumps(dict(mode=mode,contexts=len(groups),ambiguous=sum(len({tuple(r['utilities']) for r in g})>1 for g in groups.values()))),flush=True)
    rng=random.Random(4503);opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
    # Fixed budget, no test-driven selection. Soft utility targets retain ties.
    for step in range(1,241):
        m.train();row=rng.choice(labels)
        scores=candidate_scores(row,rng.randrange(3))
        utility=torch.tensor(row['mean_utilities'],dtype=scores.dtype)
        target=torch.softmax(utility*5,dim=0)
        loss=-(target*torch.log_softmax(scores*5,dim=0)).sum()-0.2*(target*scores).sum()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.))
        opt.step()
        if step%60==0:print(json.dumps(dict(step=step,loss=float(loss.detach()))),flush=True)
    torch.save(dict(ck,model=m.state_dict(),feedback_steps=240),out/(mode+'_feedback_model.pt'))
    evaluate('trained')
if __name__=='__main__':main(*sys.argv[1:])
