"""V21 diagnostic: isolate optimization, name copying and template transfer.
All models start at the same V18 checkpoint; no production changes.
"""
import json,random,sys,itertools,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config,Genesis
from evaluate_dialogue_greedy import answer

def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('checkpoint.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    rng=random.Random(2101)
    names=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    rng.shuffle(names)
    common=['Alice','Ben','Tom','Lily','Sam','Anna','Jack','Mia','Lucy','David']
    def row(q,a,c):return dict(prompt='Human: '+q+'\nGenesis:',expected=a,category=c)
    def make(pool,held=False):
        rows=[]
        for i,n in enumerate(pool):
            b=pool[(i+1)%len(pool)]
            color=['red','blue','green','yellow','white'][i%5]
            rows.extend([row(f'My name is {n}. What is my name?',n+'.','copy'),
                         row(f'{n} has a book. {n} gives it to {b}. Who has the book?',b+'.','transfer'),
                         row(f'{n} likes {color}. What color does {n} like?',color.capitalize()+'.','color'),
                         row(f'{n} has a cup. What is {n}\'s favorite food?','I do not know.','unknown')])
        return rows
    train=make(names[:25]);held=make(names[25:50]);common_test=make(common)
    paraphrase=[row(f'You can call me {n}. Which name did I give you?',n+'.','copy_paraphrase') for n in names[25:50]]
    assert len(train)==100
    assert not {r['prompt'] for r in train}&{r['prompt'] for r in held+common_test+paraphrase}
    def encode(r):
        p=tok.encode(r['prompt']).ids
        a=tok.encode(' '+r['expected']+'\n<end>').ids
        f=p+a
        assert p and a and len(f)<=cfg.context+1
        x,y=f[:-1],[-100]*(len(p)-1)+a
        assert len(x)==len(y) and y[len(p)-1]==a[0] and x[:len(p)]==p
        assert tok.decode(f)==r['prompt']+' '+r['expected']+'\n<end>'
        return x,y
    enc=[encode(r) for r in train]
    print(json.dumps(dict(audit='first_answer_token',rows=len(enc),passed=True,examples=[dict(row=r,prompt_tokens=tok.encode(r['prompt']).tokens,answer_tokens=tok.encode(' '+r['expected']+'\n<end>').tokens) for r in train[:4]],name_token_lengths={n:len(tok.encode(' '+n).ids) for n in names[:50]+common})),flush=True)
    def batch(rows):
        L=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(L-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(L-len(y)) for x,y in rows])
    @torch.no_grad()
    def evaluate(m,tag,step):
        m.eval(); report={}
        for suite,rows in [('train',train),('held',held),('common',common_test),('paraphrase',paraphrase)]:
            counts=collections.defaultdict(lambda:[0,0]);results=[]
            for r in rows:
                x,y=batch([encode(r)]);logits,loss=m(x,y)
                mask=y!=-100; correct=(logits.argmax(-1)==y)&mask
                got=answer(m,tok,r['prompt'],max_tokens=24)
                exact=got.casefold()==r['expected'].casefold()
                counts[r['category']][0]+=int(exact);counts[r['category']][1]+=1
                results.append(dict(r,actual=got,exact=exact,teacher_loss=loss.item(),teacher_tokens_correct=int(correct.sum()),teacher_tokens_total=int(mask.sum())))
            report[suite]=dict(correct=sum(r['exact'] for r in results),total=len(results),teacher_loss=sum(r['teacher_loss'] for r in results)/len(results),teacher_token_accuracy=sum(r['teacher_tokens_correct'] for r in results)/sum(r['teacher_tokens_total'] for r in results),categories=dict(counts),results=results)
        (out/f'{tag}_{step}.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,step=step,**{k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()})),flush=True)
        for suite in ['train','held','paraphrase']:
            print(json.dumps(dict(model=tag,step=step,suite=suite,samples=report[suite]['results'][:4])),flush=True)
    tok.save(str(out/'tokenizer.json'))
    for tag,lr in [('low_lr',1e-4),('high_lr',5e-4)]:
        torch.manual_seed(2102);m=Genesis(cfg);m.load_state_dict(ck['model'])
        opt=torch.optim.AdamW(m.parameters(),lr=lr)
        sampler=random.Random(2103)
        if tag=='low_lr':evaluate(m,'baseline',0)
        for step in range(1,1001):
            m.train();x,y=batch(sampler.choices(enc,k=8));_,loss=m(x,y)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            assert torch.isfinite(norm);opt.step()
            if step in [100,300,1000]:
                print(json.dumps(dict(model=tag,step=step,training_loss=loss.item(),gradient_norm=norm.item())),flush=True)
                evaluate(m,tag,step)
        torch.save(dict(model=m.state_dict(),config=vars(cfg),steps=1000,source_steps=ck.get('steps')),out/(tag+'.pt'))
if __name__=='__main__':main(*sys.argv[1:])
