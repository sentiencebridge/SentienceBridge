"""Matched additional wording-diversity pilot, frozen starting checkpoint.
Existing held-out wording and values never enter optimization. No production writes.
"""
import json,random,sys
from pathlib import Path
import torch
import train_answerability_balance as base
from local_chat import load,generate,format_request
from train_contextual_query import FACTS,QUESTIONS,NAMES,TRAIN_H,TRAIN_F,train_batch
from train_position_pilot import replay
from audit_position_transfer import reasoning

NEW_FACTS=[
 ['At home they address me as {}.','One thing I like doing is {}.','When hungry I often choose {}.'],
 ['I answer to the name {}.','I have fun when I am {}.','I am fond of the dish {}.'],
 ['My own name happens to be {}.','My hobby consists of {}.','The food I tend to pick is {}.']]
NEW_QUESTIONS=[
 ['What am I called?','What do I do as a hobby?','What is the food I like best?'],
 ['How would you address me?','What do I enjoy doing?','Which meal do I favor?'],
 ['Tell me my name.','Tell me my hobby.','Tell me my preferred food.']]
def scene(rng,diverse):
    vals=[rng.choice(p) for p in (NAMES,TRAIN_H,TRAIN_F)]
    missing=rng.randrange(3)
    fs=[rng.randrange(len(FACTS)+len(NEW_FACTS)) for _ in vals]
    qs=[rng.randrange(len(QUESTIONS)+len(NEW_QUESTIONS)) for _ in vals]
    other=rng.choice(base.TRAIN_OTHER)[missing].format(vals[missing])
    order=list(range(3));rng.shuffle(order)
    facts=[(FACTS+NEW_FACTS)[i if diverse else i%len(FACTS)][j].format(vals[j]) for j,i in enumerate(fs)]
    questions=[(QUESTIONS+NEW_QUESTIONS)[i if diverse else i%len(QUESTIONS)][j] for j,i in enumerate(qs)]
    expected=[f'Your name is {vals[0]}.',f'You enjoy {vals[1]}.',f'Your favorite food is {vals[2]}.']
    complete=' '.join(facts[j] for j in order)
    absent=' '.join(other if j==missing else facts[j] for j in order)
    known=(missing+1)%3
    return [dict(prompt=format_request(complete,questions[missing]),expected=expected[missing]),dict(prompt=format_request(absent,questions[known]),expected=expected[known]),dict(prompt=format_request(absent,questions[missing]),expected=base.UNKNOWN)]
def main(root,out):
    root,out=Path(root),Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ckpath=next(root.rglob('paired_abstention.pt'));tokpath=next(root.rglob('tokenizer.json'))
    ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    rng=random.Random(91311);held=[base.scene(rng,False) for _ in range(48)]
    suites={k:[s[k] for s in held] for k in ('complete','known','unknown')}
    suites['reasoning']=list(reasoning())
    for seed in range(30):
        a,b=scene(random.Random(seed),False),scene(random.Random(seed),True)
        assert [r['expected'] for r in a]==[r['expected'] for r in b]
    for arm in ('baseline','control','diverse'):
        torch.manual_seed(91317);m,tok=load(ckpath,tokpath)
        if arm!='baseline':
            rng=random.Random(91319);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
            for step in range(120):
                rs=scene(rng,arm=='diverse')+train_batch(rng,True)+replay(rng.randrange(2**30),3)
                x,y=base.pack(rs,tok,m.config.context);m.train();logp,_=m(x)
                mask=y.ne(-100);nll=-logp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
                loss=((nll*mask).sum(1)/mask.sum(1).clamp_min(1)).mean();assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
            torch.save(dict(ck,model=m.state_dict(),experiment=arm),out/(arm+'.pt'))
        m.eval();tok.save(str(out/'tokenizer.json'))
        for suite,rs in suites.items():
            rows=[]
            for r in rs:
                a=generate(m,tok,r['prompt'])['answer']
                rows.append(dict(r,actual=a,correct=a.casefold()==r['expected'].casefold()))
            report=dict(arm=arm,suite=suite,total=len(rows),correct=sum(r['correct'] for r in rows),abstained=sum(r['actual'].casefold()==base.UNKNOWN.casefold() for r in rows))
            print(json.dumps(report),flush=True);(out/(arm+'_'+suite+'.json')).write_text(json.dumps(dict(report=report,rows=rows)))
if __name__=='__main__':main(*sys.argv[1:])
