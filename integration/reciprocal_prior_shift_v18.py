"""Learn response likelihoods from training-only synthetic research outcomes."""
import json,sys,random,collections,unittest
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from cognitive_prompt_v3 import project

def fit_ridge(x,h,y,rank,penalty):
    # Fit centering, scaling and projection exclusively on fit rows.
    mean=h.mean(0);scale=h.std(0,unbiased=False).clamp_min(.05)
    z=(h-mean)/scale
    if rank:
        _,_,v=torch.linalg.svd(z,full_matrices=False)
        basis=v[:rank].T.contiguous()
    else:basis=torch.empty(h.shape[1],0,dtype=h.dtype)
    a=torch.cat([x,z@basis],1)
    w=torch.zeros(a.shape[1],requires_grad=True)
    b=torch.zeros((),requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=60,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(a@w+b,y)+penalty*w.square().sum()/2
        loss.backward();return loss
    opt.step(closure)
    assert torch.isfinite(w).all() and torch.isfinite(b)
    return dict(mean=mean,scale=scale,basis=basis,w=w.detach(),b=b.detach())
def predict_ridge(model,x,h):
    z=(h-model['mean'])/model['scale']
    a=torch.cat([x,z@model['basis']],1)
    return (a@model['w']+model['b']).sigmoid().clamp(.02,.98)
def group_folds(ids):
    unique=sorted(set(ids));random.Random(16017).shuffle(unique)
    fold={k:i%4 for i,k in enumerate(unique)}
    return torch.tensor([fold[k] for k in ids])
class Tests(unittest.TestCase):
    def test_group_split(self):
        ids=[str(i) for i in range(20) for _ in range(2)]
        f=group_folds(ids)
        self.assertTrue(torch.equal(f[::2],f[1::2]));self.assertEqual(set(f.tolist()),set(range(4)))
    def test_ridge(self):
        x=torch.tensor([[0.],[0.],[1.],[1.]])
        h=torch.tensor([[0.,1.],[1.,0.],[0.,1.],[1.,0.]])
        y=x[:,0]
        m=fit_ridge(x,h,y,0,.01)
        p=predict_ridge(m,x,h)
        self.assertGreater(float(p[2]),float(p[0]))
        self.assertTrue(torch.equal(p,predict_ridge(m,x,h+999)))
def main(root,out,prior):
    torch.set_num_threads(2);torch.manual_seed(4607)
    root,out=map(Path,(root,out))
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('observed_feedback_model.pt')),map_location='cpu',weights_only=True)
    m=SpanGateGenesis(Config(**ck['config']))
    m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id']
    m.load_state_dict(ck['model']);m.eval();m.requires_grad_(False)
    prompts={r['id']:r for r in json.loads((out/'prompts.json').read_text())}
    assert all(k.startswith('test_') for k in prompts)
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
    # No fitting, no labels, no optimizer invocation during this audit.
    saved=torch.load(next(Path(prior).rglob('availability_heads.pt')),map_location='cpu',weights_only=True)
    rows=[]
    with torch.no_grad():
        for k,r in prompts.items():
            a=torch.tensor(r['candidates'],dtype=torch.float32)
            assert a.ndim==2 and a.shape[1]==7
            h=features(r,0).float()[None,:].expand(len(a),-1)
            probs={name:predict_ridge(saved['ridge'][name],a,h).tolist() for name in ('ridge_symbolic','selected')}
            values={''.join(map(str,v)):{name:p[i] for name,p in probs.items()} for i,v in enumerate(r['candidates'])}
            rows.append(dict(id=k,values=values))
    handle.remove()
    (out/'likelihoods.json').write_text(json.dumps(dict(rows=rows),indent=2))
    print(json.dumps(dict(test_roots=len(rows),fitted=False,choices=saved['choices'])),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
