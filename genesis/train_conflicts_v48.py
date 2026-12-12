"""Isolated matched contradiction curriculum; no production changes.
Contrast-set methodology: https://aclanthology.org/2020.findings-emnlp.117/
"""
import json,random,sys
from pathlib import Path
import torch
import train_answerability_balance as base
from train_matched_wording_v46 import scene
from train_contextual_query import NAMES,TRAIN_H,TRAIN_F,train_batch
from train_position_pilot import replay
from audit_position_transfer import reasoning
from audit_frozen_conflicts_v47 import cases
from local_chat import load,generate,format_request

FORMS=[
 ("My name is {}.","A colleague is named {}.","What name do I use?","Your name is {}."),
 ("My hobby is {}.","A colleague enjoys {}.","What hobby do I enjoy?","You enjoy {}."),
 ("My favorite food is {}.","A colleague likes {}.","What food do I like best?","Your favorite food is {}.")]
def contrasts(rng,intervention):
    i=rng.randrange(3);a,b=rng.sample([NAMES,TRAIN_H,TRAIN_F][i],2)
    own,other,q,answer=FORMS[i];first=own.format(a)
    supported=first+" "+other.format(b)
    missing=other.format(a)+" "+other.format(b)
    conflict=first+" "+own.format(b)
    return [dict(prompt=format_request(supported,q),expected=answer.format(a)),
            dict(prompt=format_request(missing,q),expected=base.UNKNOWN),
            dict(prompt=format_request(conflict if intervention else missing,q),expected=base.UNKNOWN)]
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ckpath=next(root.rglob("diverse.pt"));tokpath=next(root.rglob("tokenizer.json"))
    ck=torch.load(ckpath,map_location="cpu",weights_only=True)
    # V47 is a previously inspected diagnostic, not an independent new test.
    suites={k:[r for r in cases() if r["kind"]==k] for k in ("supported","other_only","conflict")}
    rng=random.Random(482117);held=[base.scene(rng,False) for _ in range(48)]
    for k in ("complete","known","unknown"):suites["retention_"+k]=[s[k] for s in held]
    suites["reasoning"]=list(reasoning())
    for seed in range(40):
        a,b=contrasts(random.Random(seed),False),contrasts(random.Random(seed),True)
        assert [r["expected"] for r in a]==[r["expected"] for r in b]
        assert a[:2]==b[:2] and a[2]["prompt"]!=b[2]["prompt"]
    for arm in ("baseline","control","contrast"):
        torch.manual_seed(482119);m,tok=load(ckpath,tokpath)
        if arm!="baseline":
            rng=random.Random(482121);opt=torch.optim.AdamW(m.parameters(),lr=3e-5)
            for step in range(160):
                rs=contrasts(rng,arm=="contrast")+scene(rng,True)+train_batch(rng,True)+replay(rng.randrange(2**30),3)
                x,y=base.pack(rs,tok,m.config.context);m.train();lp,_=m(x)
                mask=y.ne(-100);nll=-lp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1)
                loss=((nll*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward()
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
            torch.save(dict(ck,model=m.state_dict(),experiment=arm),out/(arm+".pt"))
        m.eval();tok.save(str(out/"tokenizer.json"))
        for suite,rows in suites.items():
            records=[]
            for r in rows:
                a=generate(m,tok,r["prompt"])["answer"]
                records.append(dict(r,actual=a,correct=a.casefold()==r["expected"].casefold(),abstained=a.casefold()==base.UNKNOWN.casefold()))
            report=dict(arm=arm,suite=suite,total=len(records),correct=sum(r["correct"] for r in records),abstained=sum(r["abstained"] for r in records),wrong_non_abstention=sum(not r["correct"] and not r["abstained"] for r in records))
            print(json.dumps(report),flush=True);(out/(arm+"_"+suite+".json")).write_text(json.dumps(dict(report=report,records=records)))
    print(json.dumps(dict(protocol="genesis-v48-contrast",caveat="Matched 160 CPU steps; control repeats a missing-evidence example while intervention substitutes a conflict, same labels and replay. Previously inspected V47 evaluation and prior synthetic retention templates. No independent structural replication or promotion.")))
if __name__=="__main__":main(*sys.argv[1:])
