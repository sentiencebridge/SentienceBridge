"""V23 matched vocabulary-only versus causal pointer-generator comparison."""
import json,random,sys,itertools,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config,Genesis
from pointer_model_v23 import PointerGenesis
from evaluate_dialogue_greedy import answer

def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('checkpoint.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    rng=random.Random(2201);rng.shuffle(pool)
    train=pool[:700];held=pool[700:760]
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    def make(a,b,obj,kind,variant):
        if kind=='copy':
            q=[f'My name is {a}. What is my name?',f'You can call me {a}. Which name did I give you?',f'I introduce myself as {a}. Who am I?'][variant]
            expected=a
        else:
            q=[f'{a} owns a {obj}. {a} gives it to {b}. Who owns the {obj} now?',f'{a} has a {obj}. Then {a} gives it to {b}. Who has it?',f'{a} hands a {obj} to {b}. Who receives the {obj}?'][variant]
            expected=b
        return dict(prompt='Human: '+q+'\nGenesis:',expected=expected+'.',category=kind)
    def encode(r):
        p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids
        f=p+a
        assert tok.decode(f)==r['prompt']+' '+r['expected']+'\n<end>'
        assert len(f)<=cfg.context+1
        return f[:-1],[-100]*(len(p)-1)+a
    def batch(rows):
        rows=[encode(r) for r in rows];L=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(L-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(L-len(y)) for x,y in rows])
    tests={}
    for label,names,variants in [('unseen',held,[0,1]),('new_template',held,[2]),('seen_recombined',train[:25],[0,1])]:
        tests[label]=[make(a,names[(i+13)%len(names)],objects[(i+3)%8],kind,v) for i,a in enumerate(names) for kind in ['copy','transfer'] for v in variants]
    @torch.no_grad()
    def evaluate(m,tag,step):
        report={}
        for label,rows in tests.items():
            results=[]
            for r in rows:
                got=answer(m,tok,r['prompt'],max_tokens=16)
                results.append(dict(r,actual=got,exact=got.casefold()==r['expected'].casefold(),name_tokens=len(tok.encode(' '+r['expected'][:-1]).ids)))
            groups=collections.defaultdict(lambda:[0,0])
            for r in results:
                for key in [r['category'],str(r['name_tokens'])+'_name_tokens']:
                    groups[key][0]+=int(r['exact']);groups[key][1]+=1
            report[label]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(groups),results=results)
        (out/f'{tag}_{step}.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,step=step,**{k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()})),flush=True)
        print(json.dumps(dict(model=tag,step=step,samples=report['unseen']['results'][:8])),flush=True)
    tok.save(str(out/'tokenizer.json'))
    for tag in ['vocab_control','pointer']:
        torch.manual_seed(2202)
        m=PointerGenesis(cfg) if tag=='pointer' else Genesis(cfg)
        if tag=='pointer':
            m.restore_backbone(ck['model'])
            m.eval()
            with torch.no_grad():
                x=torch.tensor([[1,2,3,4]]); y=x.clone(); y[0,3]=5
                p,_=m(x); q,_=m(y)
                assert torch.allclose(p.exp().sum(-1),torch.ones_like(p[...,0]),atol=1e-5)
                assert torch.allclose(p[:,:3],q[:,:3],atol=1e-5)
            print(json.dumps(dict(audit='pointer_normalization_and_causality',passed=True)),flush=True)
        else:m.load_state_dict(ck['model'])
        torch.manual_seed(2204)
        opt=torch.optim.AdamW(m.parameters(),lr=5e-4);sampler=random.Random(2203)
        for step in range(1,1501):
            rows=[]
            for _ in range(8):
                a,b=sampler.sample(train,2);obj=sampler.choice(objects);kind=sampler.choice(['copy','transfer']);v=sampler.randrange(2)
                rows.append(make(a,b,obj,kind,v))
            m.train();x,y=batch(rows);_,loss=m(x,y)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            assert torch.isfinite(norm)
            opt.step()
            if step in [500,1500]:
                print(json.dumps(dict(model=tag,step=step,loss=loss.item())),flush=True)
                evaluate(m,tag,step)
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=1500,source_steps=ck.get('steps'),architecture='pointer' if tag=='pointer' else 'vocab'),out/(tag+'.pt'))
if __name__=='__main__':main(*sys.argv[1:])
