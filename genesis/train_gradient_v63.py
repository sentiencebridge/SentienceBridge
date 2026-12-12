"""Matched state persistence curriculum; synthetic data, CPU only.
Weston et al., https://arxiv.org/abs/1502.05698
"""
import json,random,sys,itertools
from pathlib import Path
import torch
import train_answerability_balance as base
from local_chat import load,generate
from train_matched_wording_v46 import scene
from train_position_pilot import replay
from audit_position_transfer import reasoning
from audit_object_v57 import cases
def row(ss,obj,owner):
    return dict(prompt='Human: '+' '.join(ss)+' <query_start>Who owns the '+obj+' now?<query_end>\nGenesis:',expected=owner+'.')
def sample(rng,intervention):
    a,b,c,d=rng.sample(['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni'],4)
    obj,other=rng.sample(['cup','hat','kite','lamp','bag','chair'],2)
    target=f'{a} owns a {obj}.'
    common=[f'{d} owns a {other}.',f'{d} gives the {other} to {c}.']
    unchanged=row([target,*common],obj,a)
    # Control sees equal label frequency, with a transfer to the same answer.
    control=row([f'{b} owns a {obj}.',f'{b} gives the {obj} to {a}.',common[0]],obj,a)
    transferred=row([target,f'{a} gives the {obj} to {b}.',*common],obj,b)
    # Keep labels, objects, and relative event order identical. Vary only
    # placement of the target fact among unrelated events.
    order=rng.randrange(3)
    varied=row([*common[:order],target,*common[order:]],obj,a)
    # Same context, different question; control has the same answer and object
    # in a different single-target context. Preserve single-fact replay.
    paired=row([*common[:order],target,*common[order:]],other,c)
    control_pair=row(common,other,c)
    return [varied,transferred,paired if intervention else control_pair,row([target],obj,a)]
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ckpath=next(root.rglob('persistence.pt'));tokpath=next(root.rglob('tokenizer.json'));ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    suites={}
    for r in cases():
        obj=r['q'].split()[3]
        suites.setdefault(r['kind'],[]).append(dict(prompt='Human: '+' '.join(r['sentences'])+' <query_start>'+r['q']+'<query_end>\nGenesis:',expected=r['expected']))
    suites['single_fact']=[row([f'{a} owns a {o}.'],o,a) for a in ['Karo','Tavi','Feno','Nolu'] for o in ['book','ball']]
    suites['retention']=list(reasoning())
    # Fresh recombinations: names and objects exchanged across earlier pools,
    # two unrelated events around the target, including reversed distractor order.
    suites['fresh_persistence']=[]
    for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3):
        obj,other='chair','cup'
        suites['fresh_persistence'].append(row([f'{b} owns a {other}.',f'{a} owns a {obj}.',f'{b} gives the {other} to {c}.'],obj,a))
    rng_eval=random.Random(59171)
    held=[base.scene(rng_eval,False) for _ in range(24)]
    for k in ('complete','known','unknown'):suites['language_'+k]=[x[k] for x in held]
    
    suites['fresh_order_book']=[row([f'{b} owns a ball.',f'{b} gives the ball to {c}.',f'{a} owns a book.'],'book',a) for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3)]
    suites['paired_fresh']=[]
    for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3):
        ss=[f'{b} owns a hat.',f'{a} owns a lamp.',f'{b} gives the hat to {c}.']
        suites['paired_fresh']+= [row(ss,'hat',c),row(ss,'lamp',a)]
    for arm in ('baseline','control','projected'):
        torch.manual_seed(5811);m,tok=load(ckpath,tokpath)
        if arm!='baseline':
            conflicts=0;params=[p for p in m.parameters() if p.requires_grad]
            rng=random.Random(5813);opt=torch.optim.AdamW(m.parameters(),lr=2e-5)
            for _ in range(100):
                rs=sample(rng,False)+scene(rng,True)
                seed=rng.randrange(2**30)
                old=base.scene(random.Random(seed),True)
                extra=replay(seed,3)
                rs+=extra+[old[k] for k in ('complete','known','unknown')]
                x,y=base.pack(rs,tok,m.config.context);m.train();lp,_=m(x);mask=y.ne(-100)
                nll=-lp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1);loss=((nll*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
                if arm=='projected':
                    per=(nll*mask).sum(1)/mask.sum(1).clamp_min(1)
                    start=len(rs)-len(extra)-3
                    g=torch.autograd.grad(per[:start].mean(),params,retain_graph=True,allow_unused=True)
                    h=torch.autograd.grad(per[start:].mean(),params,allow_unused=True)
                    g=[v if v is not None else torch.zeros_like(p) for v,p in zip(g,params)]
                    h=[v if v is not None else torch.zeros_like(p) for v,p in zip(h,params)]
                    dot=sum((a*b).sum() for a,b in zip(g,h));norm=sum((b*b).sum() for b in h)
                    coef=(dot/norm.clamp_min(1e-12)).clamp(max=0)
                    conflicts+=int(dot<0)
                    opt.zero_grad()
                    for p,a,b in zip(params,g,h):p.grad=(a-coef*b)*start/len(rs)+b*(len(rs)-start)/len(rs)
                else:
                    opt.zero_grad();loss.backward()
                assert torch.isfinite(loss) and torch.isfinite(torch.nn.utils.clip_grad_norm_(params,1.));opt.step()
            print(json.dumps(dict(arm=arm,projected_conflicts=conflicts)),flush=True)
            torch.save(dict(ck,model=m.state_dict(),experiment=arm),out/(arm+'.pt'))
        m.eval();tok.save(str(out/'tokenizer.json'))
        for k,rs in suites.items():
            records=[]
            for r in rs:
                cap=min(24,m.config.context-len(tok.encode(r['prompt']).ids));assert cap>0
                a=generate(m,tok,r['prompt'],max_tokens=cap)['answer'];records.append(dict(r,actual=a,correct=a.casefold()==r['expected'].casefold()))
            print(json.dumps(dict(arm=arm,suite=k,total=len(records),correct=sum(r['correct'] for r in records))),flush=True)
            (out/(arm+'_'+k+'.json')).write_text(json.dumps(records))
    print(json.dumps(dict(protocol='genesis-gradient-v63',caveat='Matched 100 steps from V58; identical examples and replay, one-sided projection of new-task gradient against replay gradient when dot product is negative; inspired by gradient surgery, not full PCGrad. Previously inspected suites are diagnostic, not fresh holdouts. No promotion.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
