"""Learn response likelihoods from training-only synthetic research outcomes."""
import json,sys,random,collections,unittest,re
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
    train_ids={r['id'] for r in labels};assert len(train_ids)*8==len(labels)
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
        return left+' '+' '.join(details)+' '+r['cue']+'\nHuman: '+right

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
    # No status labels for evaluation prompts. IDs are used only for joins.
    semantic=json.loads((out/'cue_train.json').read_text())
    assert len(semantic)==len(train_ids) and {r['id'] for r in semantic}==train_ids
    assert all(r['status'] in (0,1) for r in semantic)
    status={r['id']:r['status'] for r in semantic}
    def terms(cue):
        words=re.findall(r'[a-z]+',cue.lower())
        return set(' '.join(words[i:i+n]) for n in (1,2,3) for i in range(len(words)-n+1))
    vocab=sorted(set().union(*(terms(prompts[k]['cue']) for k in train_ids)))
    def lexical(r):
        present=terms(r['cue'])
        return torch.tensor([float(w in present) for w in vocab])
    @torch.no_grad()
    def cue_features(cue):
        p='Human: '+cue+'\nHuman: <query_start>Is the registry available?<query_end>\nGenesis:'
        ids=tok.encode(p).ids
        assert len(ids)<=m.config.context
        m(torch.tensor([ids]))
        h=captured['h'][0]
        return torch.cat([h[-1],h.mean(0)])
    # Fit cue-only classifiers once per unique sentence, not per duplicate scene.
    unique={}
    for k in sorted(train_ids):
        c=prompts[k]['cue']
        if c in unique:assert unique[c]==status[k]
        unique[c]=status[k]
    cue_vectors={c:cue_features(c) for c in sorted({r['cue'] for r in prompts.values()})}
    cue_train=sorted(unique)
    ycue=torch.tensor([unique[c] for c in cue_train],dtype=torch.float32)
    cue_h=torch.stack([cue_vectors[c] for c in cue_train])
    cue_bow=torch.stack([lexical(dict(cue=c)) for c in cue_train])
    empty=torch.empty(len(cue_train),0)
    heads={
        'lexical_semantic':fit_ridge(cue_bow,cue_h,ycue,0,.01),
        'neural_semantic':fit_ridge(empty,cue_h,ycue,8,.01)
    }
    contexts={k:features(r,0).float() for k,r in prompts.items()}
    keys=sorted(train_ids)
    hs=torch.stack([contexts[k] for k in keys])
    heads['context_semantic']=fit_ridge(torch.empty(len(keys),0),hs,torch.tensor([status[k] for k in keys],dtype=torch.float32),8,.01)
    # Explicit entity-query supervision: both targets and both independent
    # statuses, balanced order and negation. No held-out cue is used.
    def prompt_status(cue,entity):
        return 'Human: '+cue+'\nHuman: <query_start>Is the '+entity+' available?<query_end>\nGenesis:'
    augmentation=[]
    for cue,val in sorted(unique.items()):
        for entity,target in [('registry',val),('archive',1-val)]:
            for first,second in [('registry','archive'),('clinic','depot'),('library','office')]:
                text=cue.replace('registry','<first>').replace('archive','<second>').replace('<first>',first).replace('<second>',second)
                query=first if entity=='registry' else second
                augmentation.append((prompt_status(text,query),target))
    for first,second in [('registry','archive'),('clinic','depot'),('library','office')]:
        for a in (0,1):
            for b in (0,1):
                for order in (0,1):
                    statements=[f'The {first} is '+('open.' if a else 'closed.'),f'The {second} is '+('open.' if b else 'closed.')]
                    if order:statements.reverse()
                    text=' '.join(statements)
                    augmentation.extend([(prompt_status(text,first),a),(prompt_status(text,second),b)])
    unique_aug={}
    for p,y in augmentation:
        if p in unique_aug:assert unique_aug[p]==y
        unique_aug[p]=y
    aug=sorted(unique_aug.items())
    assert len(aug)>100
    assert not any(prompt_status(r['cue'],'registry') in unique_aug for k,r in prompts.items() if k not in train_ids)
    def semantic_fit(tune):
        torch.manual_seed(23017)
        net=SpanGateGenesis(Config(**ck['config']))
        net.boundary_id=ck['boundary_id'];net.end_question_id=ck['end_question_id'];net.load_state_dict(ck['model'])
        net.requires_grad_(tune)
        # Dropout disabled in both arms: identical deterministic forward policy.
        net.eval()
        captured={}
        hook=net.head.register_forward_hook(lambda module,args,output:captured.update(h=args[0]))
        head=torch.nn.Linear(2*net.config.width,1)
        opt=torch.optim.AdamW([{'params':head.parameters(),'lr':.003}]+([{'params':net.parameters(),'lr':2e-5}] if tune else []),weight_decay=.01)
        def representation(items):
            ids=[tok.encode(p).ids for p in items]
            lengths=torch.tensor([len(x) for x in ids])
            L=int(lengths.max());assert L<=net.config.context
            x=torch.tensor([v+[0]*(L-len(v)) for v in ids])
            net(x)
            h=captured['h'];mask=torch.arange(L)[None,:]<lengths[:,None]
            return torch.cat([h[torch.arange(len(ids)),lengths-1],(h*mask[:,:,None]).sum(1)/lengths[:,None]],1)
        rng=random.Random(23019)
        for step in range(120):
            batch=rng.sample(aug,12)
            p,y=zip(*batch)
            pred=head(representation(p)).squeeze(-1)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,torch.tensor(y,dtype=torch.float32))
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward()
            assert torch.isfinite(torch.nn.utils.clip_grad_norm_(list(head.parameters())+([p for p in net.parameters() if p.grad is not None] if tune else []),1.))
            opt.step()
            if (step+1)%40==0:print(json.dumps(dict(arm='tuned_head' if tune else 'frozen_head',step=step+1,loss=float(loss))),flush=True)
        net.eval();head.eval()
        with torch.no_grad():
            cues=sorted({r['cue'] for r in prompts.values()})
            pred={}
            for i in range(0,len(cues),12):
                batch=cues[i:i+12]
                prob=head(representation([prompt_status(c,'registry') for c in batch])).squeeze(-1).sigmoid().clamp(.02,.98).tolist()
                pred.update(zip(batch,prob))
        hook.remove()
        torch.save(dict(ck,model=net.state_dict(),semantic_head=head.state_dict(),semantic_steps=120,augmented_training=len(aug)),out/('tuned_semantic.pt' if tune else 'frozen_semantic.pt'))
        return pred
    extra={'frozen_head':semantic_fit(False),'tuned_head':semantic_fit(True)}
    # Fit a separate response channel. Status is supervised only in training.
    x=torch.tensor([r['f'] for r in labels],dtype=torch.float32)
    y=torch.tensor([r['y'] for r in labels],dtype=torch.float32)
    st=torch.tensor([status[r['id']] for r in labels],dtype=torch.float32).unsqueeze(1)
    # rank zero, no neural features in this channel. Identical channel shared by all semantic arms.
    dummy=torch.zeros(len(labels),1)
    response=fit_ridge(torch.cat([x,st],1),dummy,y,0,.01)
    structured=fit_ridge(x,dummy,y,0,.01)
    torch.save(dict(heads=heads,response=response,structured=structured,vocab=vocab),out/'semantic_channel_heads.pt')
    rows=[]
    with torch.no_grad():
        for k,r in prompts.items():
            if k in train_ids:continue
            assert k.startswith('test_')
            a=torch.tensor(r['candidates'],dtype=torch.float32)
            assert a.ndim==2 and a.shape[1]==7
            ch=cue_vectors[r['cue']][None,:]
            q={'lexical_semantic':float(predict_ridge(heads['lexical_semantic'],lexical(r)[None,:],ch)[0]),
               'neural_semantic':float(predict_ridge(heads['neural_semantic'],torch.empty(1,0),ch)[0]),
               'context_semantic':float(predict_ridge(heads['context_semantic'],torch.empty(1,0),contexts[k][None,:])[0])}
            q.update({name:p[r['cue']] for name,p in extra.items()})
            d=torch.zeros(len(a),1)
            p0=predict_ridge(response,torch.cat([a,d],1),d)
            p1=predict_ridge(response,torch.cat([a,torch.ones_like(d)],1),d)
            probs={'structured':predict_ridge(structured,a,d).tolist(),'status0':p0.tolist(),'status1':p1.tolist(),**{name:((1-v)*p0+v*p1).tolist() for name,v in q.items()}}
            values={''.join(map(str,v)):{name:p[i] for name,p in probs.items()} for i,v in enumerate(r['candidates'])}
            rows.append(dict(id=k,values=values,status=q))
    handle.remove()
    assert len(rows)==len(prompts)-len(train_ids)
    (out/'likelihoods.json').write_text(json.dumps(dict(rows=rows),indent=2))
    print(json.dumps(dict(train_rows=len(labels),unique_supervised_cues=len(unique),test_prompts=len(rows),lexical_dimensions=len(vocab),neural_rank=8)),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:unittest.main(argv=[sys.argv[0]])
    else:main(*sys.argv[1:])
