"""Matched V24 pointer vs gated working memory, with randomized relational probes."""
import random,json,sys,itertools,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from pointer_model_v23 import PointerGenesis
from memory_model_v24 import MemoryGenesis
from evaluate_dialogue_greedy import answer

def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('pointer.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    random.Random(2201).shuffle(pool)
    # Reserve names never used in V23 training or V23 evaluation.
    train=pool[:700];held=pool[760:900]
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    kinds=['chain','distractor','return','revision','unknown','identity']
    def make(rng,names,kind,hops,variant):
        a,b,c,d,e,f=rng.sample(names,6);obj,other=rng.sample(objects,2)
        if kind=='identity':
            q=[f'My name is {a}. {b} is my friend. What is my name?',f'You can call me {a}. My friend is {b}. Which name did I give you?',f'I introduce myself as {a}. My friend is {b}. Who am I?'][variant];expected=a
        elif kind=='revision':
            q=f'{a} says the {obj} belongs to {b}. Later {a} corrects this: the {obj} belongs to {c}. {d} has a {other}.'
            expected=c
        elif kind=='unknown':
            q=f'{a} owns a {obj}. {a} gives it to {b}. {c} owns a {other}. Who owns the missing notebook?'
            expected='I do not know'
        else:
            chain=[a,b,c,d,e][:hops+1]
            q=f'{a} owns a {obj}.'
            for i,(src,dst) in enumerate(zip(chain,chain[1:])):
                q+=' '+([f'{src} gives the {obj} to {dst}.',f'{src} hands the {obj} to {dst}.',f'{dst} receives the {obj} from {src}.'][variant])
                if kind=='distractor':q+=f' {f} has a {other}.'
            expected=chain[-1]
            if kind=='return':
                q+=f' {expected} returns the {obj} to {a}.';expected=a
        if kind not in ('unknown','identity'):
            q+=' '+[f'Who owns the {obj} now?',f'Who has the {obj}?',f'Who is the current owner of the {obj}?'][variant]
        return dict(prompt='Human: '+q+'\nGenesis:',expected=expected+'.',category=kind,hops=hops,variant=variant)
    tests={}
    for label,hops,variants in [('unseen_entities',[1,2],[0,1]),('longer_chain',[3,4],[0,1]),('new_phrasing',[1,2],[2])]:
        rng=random.Random(2400+len(tests))
        tests[label]=[make(rng,held,kind,rng.choice(hops),rng.choice(variants)) for kind in kinds for _ in range(40) if label!='longer_chain' or kind in ('chain','distractor','return')]
    def encode(r):
        p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids;f=p+a
        assert len(f)<=cfg.context+1 and tok.decode(f)==r['prompt']+' '+r['expected']+'\n<end>'
        return f[:-1],[-100]*(len(p)-1)+a
    def batch(rows):
        rows=[encode(r) for r in rows];L=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(L-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(L-len(y)) for x,y in rows])
    @torch.no_grad()
    def evaluate(m,tag,step):
        m.eval();report={}
        for label,rows in tests.items():
            results=[];groups=collections.defaultdict(lambda:[0,0])
            for r in rows:
                got=answer(m,tok,r['prompt'],max_tokens=24)
                exact=got.casefold()==r['expected'].casefold()
                results.append(dict(r,actual=got,exact=exact))
                groups[r['category']][0]+=int(exact);groups[r['category']][1]+=1
            report[label]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(groups),results=results)
        (out/f'{tag}_{step}.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,step=step,**{k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()})),flush=True)
        for label in tests:
            print(json.dumps(dict(model=tag,step=step,suite=label,samples=[next(r for r in report[label]['results'] if r['category']==kind) for kind in report[label]['categories']])),flush=True)
    tok.save(str(out/'tokenizer.json'))
    for tag in ['pointer_control','working_memory']:
        torch.manual_seed(2401)
        m=MemoryGenesis(cfg) if tag=='working_memory' else PointerGenesis(cfg)
        if tag=='working_memory':
            m.restore_pointer(ck['model']);m.eval()
            ref=PointerGenesis(cfg);ref.load_state_dict(ck['model']);ref.eval()
            with torch.no_grad():
                x=torch.tensor([[1,2,3,4,5,6,7]]);y=x.clone();y[0,5:]=torch.tensor([8,9])
                p,_=m(x);q,_=m(y);r,_=ref(x)
                assert torch.allclose(p,r,atol=1e-5)
                m.memory_read.weight.normal_(0,.02)
                p,_=m(x);q,_=m(y)
                assert torch.allclose(p[:,:5],q[:,:5],atol=1e-5)
                assert torch.allclose(p.exp().sum(-1),torch.ones_like(p[...,0]),atol=1e-5)
                m.memory_read.weight.zero_()
            print(json.dumps(dict(audit='initial_equivalence_and_nonzero_memory_causality',passed=True)),flush=True)
        else:m.load_state_dict(ck['model']);evaluate(m,'v23_baseline',0)
        torch.manual_seed(2402);sampler=random.Random(2403)
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
        for step in range(1,1501):
            rows=[make(sampler,train,sampler.choice(kinds),sampler.randint(1,2),sampler.randrange(2)) for _ in range(8)]
            m.train();x,y=batch(rows);_,loss=m(x,y)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            assert torch.isfinite(norm);opt.step()
            if step in (500,1500):
                print(json.dumps(dict(model=tag,step=step,loss=loss.item())),flush=True)
                evaluate(m,tag,step)
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=1500,source_steps=ck.get('steps'),architecture=tag),out/(tag+'.pt'))
if __name__=='__main__':main(*sys.argv[1:])
