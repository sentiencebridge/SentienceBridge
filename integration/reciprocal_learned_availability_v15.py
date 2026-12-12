"""Learn response likelihoods from training-only synthetic research outcomes."""
import json,sys,random,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from cognitive_prompt_v3 import project

def main(root,out):
    torch.set_num_threads(2);torch.manual_seed(4607)
    root,out=map(Path,(root,out))
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('observed_feedback_model.pt')),map_location='cpu',weights_only=True)
    m=SpanGateGenesis(Config(**ck['config']))
    m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
    m.load_state_dict(ck['model']);m.eval();m.requires_grad_(False)
    prompts={r['id']:r for r in json.loads((out/'prompts.json').read_text())}
    labels=json.loads((out/'train.json').read_text())
    assert all(r['id'].startswith('train_') and len(r['f'])==7 and r['y'] in (0,1) for r in labels)
    train_ids={r['id'] for r in labels};assert len(train_ids)*2==len(labels)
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
    # Extract each frozen public context exactly once.
    contexts={k:features(r,0).float() for k,r in prompts.items()}
    x=torch.tensor([r['f'] for r in labels],dtype=torch.float32)
    h=torch.stack([contexts[r['id']] for r in labels])
    y=torch.tensor([r['y'] for r in labels],dtype=torch.float32)
    mean=h.mean(0);scale=h.std(0,unbiased=False).clamp_min(.05)
    h=(h-mean)/scale
    # Scale neural channels as a group, so their width does not arbitrarily
    # dominate the seven bounded structured features.
    h=h/(h.shape[1]/7)**.5
    constant=float((y.sum()+1)/(len(y)+2))
    heads={}
    for name,a in [('symbolic',x),('symbolic_mlp',x),('hybrid',torch.cat([x,h],1))]:
        torch.manual_seed(15007)
        head=torch.nn.Linear(a.shape[1],1) if name=='symbolic' else torch.nn.Sequential(torch.nn.Linear(a.shape[1],16),torch.nn.Tanh(),torch.nn.Linear(16,1))
        opt=torch.optim.AdamW(head.parameters(),lr=.01,weight_decay=.02)
        for step in range(180):
            logits=head(a).squeeze(-1)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
        heads[name]=head.eval()
        print(json.dumps(dict(arm=name,train_bce=float(loss))),flush=True)
    torch.save(dict(mean=mean,scale=scale,heads={k:v.state_dict() for k,v in heads.items()},constant=constant),out/'availability_heads.pt')
    rows=[]
    with torch.no_grad():
        for k,r in prompts.items():
            if k in train_ids:continue
            assert k.startswith('test_')
            a=torch.tensor(r['candidates'],dtype=torch.float32)
            assert a.ndim==2 and a.shape[1]==7
            f=(contexts[k]-mean)/scale/(h.shape[1]/7)**.5
            hybrid=torch.cat([a,f[None,:].expand(len(a),-1)],1)
            probs={name:head(hybrid if name=='hybrid' else a).squeeze(-1).sigmoid().clamp(.02,.98).tolist() for name,head in heads.items()}
            values={}
            for i,v in enumerate(r['candidates']):
                key=''.join(map(str,v))
                values[key]=dict(constant=constant,**{name:p[i] for name,p in probs.items()})
            rows.append(dict(id=k,values=values))
    handle.remove()
    assert len(rows)==len(prompts)-len(train_ids)
    (out/'likelihoods.json').write_text(json.dumps(dict(rows=rows),indent=2))
    print(json.dumps(dict(train_rows=len(labels),test_roots=len(rows),constant=constant)),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
