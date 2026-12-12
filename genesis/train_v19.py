"""V19 language and reasoning integration, with a language-only matched control."""
import json,random,sys,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Genesis,Config
from prepare_dialogue_v14 import curriculum
from prepare_reasoning_v16 import reasoning
from prepare_transfer_v15 import build
from evaluate_dialogue_greedy import answer

def main(root,stories,out):
    root,stories,out=map(Path,(root,stories,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('checkpoint.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    old,extra,conv,fresh,regression,composition,targeted,conversation=curriculum()
    direct,traced,state,trace=reasoning()
    transfer=build()
    suites=dict(fresh=fresh,regression=regression,composition=composition,targeted=targeted,conversation=conversation,transfer=transfer,state=state,trace=trace)
    reserved={r['prompt'] for g in suites.values() for r in g}
    assert not reserved & {r['prompt'] for r in old+extra+conv+direct+traced}
    def encode(r):
        p=tok.encode(r['prompt']).ids
        a=tok.encode(' '+r['expected']+'\n<end>').ids
        f=p+a
        assert len(f)<=cfg.context+1 and p and a,(len(f),r)
        return f[:-1],[-100]*(len(p)-1)+a
    groups=[[encode(r) for r in g] for g in [old,extra,conv,direct,traced]]
    ids={k:torch.tensor(tok.encode((stories/(k+'.txt')).read_text()).ids) for k in ['train','validation']}
    def batch(split,rng):
        v=ids[split];starts=[rng.randrange(len(v)-128) for _ in range(8)]
        return torch.stack([v[i:i+128] for i in starts]),torch.stack([v[i+1:i+129] for i in starts])
    @torch.no_grad()
    def evaluate(m,tag):
        m.eval();rng=random.Random(190)
        losses=[m(*batch('validation',rng))[1].item() for _ in range(30)]
        report=dict(story_validation_loss=sum(losses)/len(losses))
        for name,rows in suites.items():
            results=[]
            for r in rows:
                got=answer(m,tok,r['prompt'],max_tokens=80 if name in ('trace','conversation') else 48)
                results.append(dict(r,actual=got,exact=got.casefold()==r['expected'].casefold()))
            report[name]=dict(correct=sum(r['exact'] for r in results),total=len(results),results=results)
        (out/(tag+'_scores.json')).write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,**{k:({a:b for a,b in v.items() if a!='results'} if isinstance(v,dict) else v) for k,v in report.items()})),flush=True)
        for name in ('conversation','state','trace'):
            print(json.dumps(dict(model=tag,suite=name,samples=report[name]['results'][:4])),flush=True)
    baseline=Genesis(cfg);baseline.load_state_dict(ck['model'])
    evaluate(baseline,'baseline')
    tok.save(str(out/'tokenizer.json'))
    for tag in ['language_control','integrated']:
        torch.manual_seed(1901);m=Genesis(cfg);m.load_state_dict(ck['model'])
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
        rng=random.Random(1902);srng=random.Random(1903)
        for step in range(1,1501):
            m.train();sx,sy=batch('train',srng);_,lang=m(sx,sy)
            loss=lang
            if tag=='integrated':
                rows=[r for group,k in zip(groups,[2,1,2,2,1]) for r in rng.choices(group,k=k)]
                length=max(len(x) for x,y in rows)
                x=torch.tensor([x+[0]*(length-len(x)) for x,y in rows])
                y=torch.tensor([y+[-100]*(length-len(y)) for x,y in rows])
                _,dialogue=m(x,y);loss=dialogue+0.5*lang
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if step%300==0:print(json.dumps(dict(model=tag,step=step,loss=loss.item())),flush=True)
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=ck.get('steps',0)+1500),out/(tag+'.pt'))
        evaluate(m,tag)
if __name__=='__main__':main(*sys.argv[1:])
