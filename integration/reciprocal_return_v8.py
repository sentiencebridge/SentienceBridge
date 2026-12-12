"""Frozen representation vs sequence score; supervised action utility head.
Only simulator training labels are used for fitting. Output is a bounded action,
not free language generation. No symbolic recommendation enters the head.
"""
import json,sys,random,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from cognitive_prompt_v3 import project

def main(root,out,prior_root):
    torch.set_num_threads(2);torch.manual_seed(4607)
    root,out=map(Path,(root,out))
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('observed_feedback_model.pt')),map_location='cpu',weights_only=True)
    m=SpanGateGenesis(Config(**ck['config']))
    m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
    m.load_state_dict(ck['model']);m.eval();m.requires_grad_(False)
    prompts={r['id']:r for r in json.loads((out/'prompts.json').read_text())}
    labels=json.loads((out/'train.json').read_text())
    assert all(r['id'].startswith('calibration_') and int(r['id'].split('_')[1])%4!=0 for r in labels)
    train_ids={r['id'] for r in labels};assert len(train_ids)==len(labels)
    actions=['No check selected.','Check the first report.','Check the second report.']
    def prompt(r,variant=0):
        c=r['context']
        assert set(c)=={'claim','evidence','observations','attestations'}
        base=project(dict(r,context={k:c[k] for k in ('claim','evidence')}),'evidence',variant)
        names={'mem_first':'first','mem_second':'second','mem_base':'base','mem_extra':'extra','mem_independent':'independent'}
        details=[]
        for a in c['attestations']:
            o=next(o for o in c['observations'] if o['id']==a['id'])
            origins=','.join(x.removeprefix('synthetic:') for x in a['witnessOrigins'])
            verified=(o['verifiedOrigin'] or 'none').removeprefix('synthetic:')
            details.append(f"{names[a['id']]} {o['status']} witnesses {origins} verified {verified}.")
        left,right=base.rsplit('\nHuman: ',1)
        return left+' '+' '.join(details)+'\nHuman: '+right

    def valid(r):
        # Eligibility is observable, not a predicted utility or expert decision.
        d={x['id'] for x in r['context']['observations'] if x['status']=='disputed'}
        return torch.tensor([True,'mem_first' in d,'mem_second' in d])
    def select(scores,mask):
        assert scores.shape==mask.shape and mask[0] and torch.isfinite(scores).all()
        return int(scores.masked_fill(~mask,-torch.inf).argmax())
    captured={}
    def hook(module,inputs,output):captured['h']=inputs[0].detach()
    handle=m.head.register_forward_hook(hook)
    @torch.no_grad()
    def features(r,variant):
        p=tok.encode(prompt(r,variant)).ids
        assert len(p)+32<=m.config.context
        m(torch.tensor([p]))
        h=captured['h'][0]
        return torch.cat((h[-1],h.mean(0)),dim=0)
    @torch.no_grad()
    def sequence_scores(r):
        p=tok.encode(prompt(r)).ids
        values=[]
        for a in actions:
            suffix=tok.encode(' '+a+'\n<end>').ids
            ids=p+suffix
            logp,_=m(torch.tensor([ids[:-1]]))
            v=logp[0,len(p)-1:].gather(1,torch.tensor(suffix).unsqueeze(1)).mean()
            values.append(v)
        return torch.stack(values)
    # Features and labels from training episodes alone fit normalization and head.
    x=torch.stack([features(prompts[r['id']],v) for r in labels for v in range(3)])
    y=torch.tensor([[[0 if a is None else a for a in row] for row in r['returns']] for r in labels for v in range(3)],dtype=torch.float32)
    masks=torch.stack([valid(prompts[r['id']]) for r in labels for v in range(3)])
    assert torch.equal(masks,torch.tensor([r['legal'] for r in labels for v in range(3)]))
    masks=masks[:,None,:].expand(-1,2,-1)
    assert y.shape==masks.shape and torch.isfinite(y).all()
    center=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.05)
    x=(x-center)/scale
    linear=torch.nn.Linear(x.shape[1],6)
    opt=torch.optim.AdamW(linear.parameters(),lr=.003,weight_decay=.02)
    rng=random.Random(4608)
    for step in range(240):
        idx=torch.tensor(rng.sample(range(len(x)),min(24,len(x))))
        pred=linear(x[idx]).reshape(-1,2,3);mask=masks[idx]
        loss=((pred-y[idx]).square()*mask).sum()/mask.sum()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(head=linear.state_dict(),center=center,scale=scale,source='v8-symbolic-continuation-return'),out/'return_head.pt')
    old=torch.load(next(Path(prior_root).rglob('success_head.pt')),map_location='cpu',weights_only=True)
    prior=torch.nn.Linear(x.shape[1],3);prior.load_state_dict(old['head']);prior.eval()
    linear.eval();records=[]
    with torch.no_grad():
        for key,r in prompts.items():
            if key in train_ids:continue
            f=features(r,0);p=linear((f-center)/scale).reshape(2,3)
            q=prior((f-old['center'])/old['scale']).sigmoid()
            assert torch.isfinite(p).all() and torch.isfinite(q).all()
            records.append(dict(id=key,returns=p.tolist(),probabilities=q.tolist(),prior=q.tolist()))
    handle.remove()
    (out/'scores.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(dict(train_rows=len(labels),evaluation_rows=len(records),loss=float(loss))),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
