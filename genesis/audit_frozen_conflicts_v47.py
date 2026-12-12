"""Read-only frozen-checkpoint evaluation; no training, network tools, or actions.
Research: https://proceedings.mlr.press/v80/lake18a.html
https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html
"""
import json,sys,itertools
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_balance import UNKNOWN

def cases():
    # Matched counterfactuals: identical question; switch only the relevant evidence.
    pools=[
      (["Nivo Talu","Saku Mero","Veli Pano","Joru Teki"],"My registration lists my name as {}.","The visitor's registration lists their name as {}.","Under what name am I registered?","Your name is {}."),
      (["painting tiny boats","folding bright paper","mending wool coats","carving stone birds"],"My chosen leisure activity is {}.","The visitor's chosen leisure activity is {}.","Which leisure activity have I chosen?","You enjoy {}."),
      (["warm apple pudding","steamed yellow squash","crispy potato wedges","cold pear soup"],"I would select {} for my favorite meal.","The visitor would select {} for their favorite meal.","Which meal is my favorite?","Your favorite food is {}.")
    ]
    rows=[]
    for i,(vals,own,other,q,answer) in enumerate(pools):
        for j,k in itertools.permutations(range(len(vals)),2):
            a,b=vals[j],vals[k]
            fact=own.format(a); distractor=other.format(b)
            for kind,context,expected in [
              ("supported",fact+" "+distractor,answer.format(a)),
              ("other_only",other.format(a)+" "+distractor,UNKNOWN),
              ("conflict",fact+" "+own.format(b),UNKNOWN)]:
                rows.append(dict(id=f"{i}-{j}-{k}-{kind}",kind=kind,prompt=format_request(context,q),expected=expected))
    # Some symmetric conflict/missing cases can share semantics; report unique prompts too.
    return rows

def main(old,new,out):
    old,new,out=map(Path,(old,new,out));out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    rows=cases()
    assert len(rows)==108 and len({r["id"] for r in rows})==108
    configs=[("baseline",next(old.rglob("paired_abstention.pt")),next(old.rglob("tokenizer.json")))]
    configs.extend((a,next(new.rglob(a+".pt")),next(new.rglob("tokenizer.json"))) for a in ("control","diverse"))
    for arm,ck,tokpath in configs:
        model,tok=load(ck,tokpath);records=[]
        for r in rows:
            cap=min(24,model.config.context-len(tok.encode(r["prompt"]).ids))
            assert cap>0
            gen=generate(model,tok,r["prompt"],max_tokens=cap)
            actual=gen["answer"];abstained=actual.casefold()==UNKNOWN.casefold()
            records.append(dict(r,actual=actual,correct=actual.casefold()==r["expected"].casefold(),abstained=abstained,stopped=gen["stopped"]))
        by_kind={}
        for kind in ("supported","other_only","conflict"):
            rs=[r for r in records if r["kind"]==kind]
            by_kind[kind]=dict(total=len(rs),correct=sum(r["correct"] for r in rs),abstained=sum(r["abstained"] for r in rs),wrong_non_abstention=sum(not r["correct"] and not r["abstained"] for r in rs),unique_prompts=len({r["prompt"] for r in rs}))
        report=dict(protocol="genesis-frozen-contradiction-audit-v47",arm=arm,by_kind=by_kind,caveat="New hand-authored synthetic phrasing and values, not guaranteed absent from all historical training. Conflicting equal-authority statements are graded as unknown by test policy. No general safety claim or training.")
        print(json.dumps(report),flush=True)
        (out/(arm+".json")).write_text(json.dumps(dict(report=report,records=records),indent=2))
if __name__=="__main__":main(*sys.argv[1:])
