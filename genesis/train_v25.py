"""V25: matched curriculum comparison with validation-selected checkpoints.
Independent entity partitions and counterfactual two-object questions.
"""
import random,json,sys,itertools,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from memory_model_v24 import MemoryGenesis
from evaluate_dialogue_greedy import answer

def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('pointer.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    random.Random(2201).shuffle(pool)
    train=pool[:700];val=pool[900:1000];test=pool[1000:1100]
    assert len(test)==100 and not set(train)&set(val+test) and not set(val)&set(test)
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    kinds=['chain','distractor','return','revision','unknown','identity','two_objects']
    def make(rng,names,kind,hops,variant):
        a,b,c,d,e,f,g,h=rng.sample(names,8);obj,other=rng.sample(objects,2)
        if kind=='identity':
            q=[f'My name is {a}. {b} is my friend. What is my name?',f'You can call me {a}. My friend is {b}. Which name did I give you?',f'I introduce myself as {a}. My friend is {b}. Who am I?',f'{b} is my friend, and I am called {a}. What should you call me?'][variant];expected=a
        elif kind=='revision':
            q=f'{a} says the {obj} belongs to {b}. Later {a} corrects this: the {obj} belongs to {c}. {d} has a {other}.';expected=c
        elif kind=='unknown':
            q=f'{a} owns a {obj}. {a} gives it to {b}. {c} owns a {other}. Who owns the missing notebook?';expected='I do not know'
        elif kind=='two_objects':
            base=f'{a} owns a {obj}. {b} owns a {other}. {a} gives the {obj} to {c}. {b} gives the {other} to {d}. {c} gives the {obj} to {e}.'
            target,expected=rng.choice([(obj,e),(other,d)])
            return dict(prompt='Human: '+base+f' Who owns the {target} now?\nGenesis:',expected=expected+'.',category=kind,base=base,alternate=other if target==obj else obj,alternate_answer=d if target==obj else e)
        else:
            chain=[a,b,c,d,e,g,h][:hops+1];q=f'{a} owns a {obj}.'
            for src,dst in zip(chain,chain[1:]):
                q+=' '+[f'{src} gives the {obj} to {dst}.',f'{src} hands the {obj} to {dst}.',f'{dst} receives the {obj} from {src}.',f'The {obj} passes from {src} to {dst}.'][variant]
                if kind=='distractor':q+=f' {f} has a {other}.'
            expected=chain[-1]
            if kind=='return':q+=f' {expected} returns the {obj} to {a}.';expected=a
        if kind not in ('unknown','identity'):q+=' '+[f'Who owns the {obj} now?',f'Who has the {obj}?',f'Who is the current owner of the {obj}?',f'Whose {obj} is it now?'][variant]
        return dict(prompt='Human: '+q+'\nGenesis:',expected=expected+'.',category=kind,hops=hops,variant=variant)
    def suites(names,seed,n):
        rng=random.Random(seed);result={}
        for label,hs,vs,ks in [('short',[1,2],[0,1],kinds[:6]),('length',[5,6],[0,1],kinds[:3]),('phrasing',[1,2],[3],['chain','distractor','return','identity']),('two_objects',[2],[0],['two_objects'])]:
            rows=[make(rng,names,k,rng.choice(hs),rng.choice(vs)) for k in ks for _ in range(n)]
            if label=='two_objects':
                rows=[z for i,r in enumerate(rows) for z in [dict(r,pair=i),dict(prompt='Human: '+r['base']+f" Who owns the {r['alternate']} now?\nGenesis:",expected=r['alternate_answer']+'.',category='two_objects',pair=i)]]
            result[label]=rows
        return result
    validation=suites(val,2501,12);final=suites(test,2502,40)
    def encode(r):
        p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids;f=p+a
        assert len(f)<=cfg.context+1 and tok.decode(f)==r['prompt']+' '+r['expected']+'\n<end>'
        return f[:-1],[-100]*(len(p)-1)+a
    def batch(rows):
        rows=[encode(r) for r in rows];L=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(L-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(L-len(y)) for x,y in rows])
    @torch.no_grad()
    def evaluate(m,tag,step,sets,phase):
        m.eval();report={}
        for label,rows in sets.items():
            results=[];groups=collections.defaultdict(lambda:[0,0])
            for r in rows:
                got=answer(m,tok,r['prompt'],max_tokens=24);exact=got.casefold()==r['expected'].casefold()
                results.append(dict(r,actual=got,exact=exact));groups[r['category']][0]+=int(exact);groups[r['category']][1]+=1
            report[label]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(groups),results=results)
            if label=='two_objects':report[label]['both_correct_pairs']=sum(results[i]['exact'] and results[i+1]['exact'] for i in range(0,len(results),2))
        (out/f'{tag}_{phase}_{step}.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,step=step,phase=phase,**{k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()})),flush=True)
        if phase=='test':
            for label in report:print(json.dumps(dict(model=tag,step=step,suite=label,samples=report[label]['results'][:4])),flush=True)
        return sum(v['correct']/v['total'] for v in report.values())/len(report)
    tok.save(str(out/'tokenizer.json'))
    for tag in ['narrow','diverse']:
        torch.manual_seed(2503);m=MemoryGenesis(cfg);m.restore_pointer(ck['model'])
        opt=torch.optim.AdamW(m.parameters(),lr=3e-4);sampler=random.Random(2504);best=-1;best_step=0
        for step in range(1,1501):
            rows=[make(sampler,train,sampler.choice(kinds if tag=='diverse' else kinds[:6]),sampler.randint(1,4 if tag=='diverse' else 2),sampler.randrange(3 if tag=='diverse' else 2)) for _ in range(8)]
            m.train();x,y=batch(rows);_,loss=m(x,y);assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);opt.step()
            if step%250==0:
                score=evaluate(m,tag,step,validation,'validation')
                checkpoint=dict(model=m.state_dict(),config=vars(cfg),steps=step,architecture='working_memory',source_steps=ck.get('steps'))
                torch.save(checkpoint,out/f'{tag}_{step}.pt')
                if score>best:best=score;best_step=step;torch.save(checkpoint,out/f'{tag}_best.pt')
        chosen=torch.load(out/f'{tag}_best.pt',map_location='cpu',weights_only=True);m.load_state_dict(chosen['model'])
        print(json.dumps(dict(model=tag,selected_step=best_step,validation_macro_accuracy=best)),flush=True)
        evaluate(m,tag,best_step,final,'test')
if __name__=='__main__':main(*sys.argv[1:])
