"""Fit baseline-relative return with symbolic/neural feature ablations; training labels only."""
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
    # Fit only on training episodes; regularization fixed before evaluation.
    x=torch.stack([features(prompts[r['id']],0) for r in labels]).double()
    z=torch.tensor([prompts[r['id']]['symbolic'] for r in labels],dtype=torch.float64)
    y=torch.tensor([[[0 if a is None else a for a in row] for row in r['returns']] for r in labels],dtype=torch.float64)
    mask=torch.tensor([r['legal'] for r in labels])
    base=torch.tensor([prompts[r['id']]['baseline'] for r in labels])
    assert mask.gather(1,base[:,None]).all()
    y=y-y.gather(2,base[:,None,None].expand(-1,2,1))
    def fit(a):
        mean=a.mean(0);scale=a.std(0,unbiased=False).clamp_min(.05)
        a=(a-mean)/scale
        a=torch.cat([a,torch.ones(len(a),1,dtype=a.dtype)],1)
        weights=[]
        for k in range(2):
            for j in range(3):
                v=a[mask[:,j]];target=y[mask[:,j],k,j]
                reg=torch.eye(a.shape[1],dtype=a.dtype)*10
                reg[-1,-1]=.01
                weights.append(torch.linalg.solve(v.T@v+reg,v.T@target))
        return dict(mean=mean,scale=scale,weights=torch.stack(weights,1))
    heads={name:fit(a) for name,a in [('neural_residual',x),('symbolic_residual',z),('hybrid',torch.cat([z,x],1))]}
    torch.save(heads,out/'residual_heads.pt')
    old=torch.load(next(Path(prior_root).rglob('success_head.pt')),map_location='cpu',weights_only=True)
    prior=torch.nn.Linear(x.shape[1],3);prior.load_state_dict(old['head']);prior.eval()
    records=[]
    with torch.no_grad():
        for key,r in prompts.items():
            if key in train_ids:continue
            f=features(r,0);z=torch.tensor(r['symbolic'],dtype=torch.float64)
            q=prior((f-old['center'])/old['scale']).sigmoid()
            record=dict(id=key,probabilities=q.tolist(),prior=q.tolist())
            for name,a in [('neural_residual',f.double()),('symbolic_residual',z),('hybrid',torch.cat([z,f.double()]))]:
                head=heads[name];v=torch.cat([(a-head['mean'])/head['scale'],torch.ones(1,dtype=a.dtype)])@head['weights']
                v=v.reshape(2,3);v=v-v[:,r['baseline']:r['baseline']+1]
                assert torch.isfinite(v).all()
                record[name]=v.tolist()
            records.append(record)
    handle.remove()
    (out/'scores.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(dict(train_rows=len(labels),evaluation_rows=len(records),heads=list(heads))),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
