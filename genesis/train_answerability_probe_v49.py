"""Train a separate answerability probe on frozen Genesis representations.
No model weight changes. SQuAD 2.0: https://aclanthology.org/P18-2124/
"""
import json,random,sys
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_balance import UNKNOWN
from train_conflicts_v48 import contrasts
from train_matched_wording_v46 import scene
from audit_frozen_conflicts_v47 import cases

def features(m,tok,prompt):
    ids=torch.tensor([tok.encode(prompt).ids]);assert ids.shape[1]<=m.config.context
    captured=[]
    hook=m.norm.register_forward_hook(lambda mod,inp,out:captured.append(out.detach()))
    try:
        with torch.no_grad():lp,_=m(ids)
    finally:hook.remove()
    h=captured[0][0];q=m.question_vector[0,-1].detach()
    # Actual frozen representations and evidence distribution, no answer label or reference.
    att=m.evidence_attention[0,-1].detach().exp()
    return torch.cat([h[-1],h.mean(0),q,att@h,torch.tensor([float(att.max()),float(-(att*att.clamp_min(1e-12).log()).sum()),float(lp[0,-1].max())])])
def fresh():
    pools=[(["Daro Feni","Lomu Seka","Nali Ravo"],"The name I have provided is {}.","A guest has provided the name {}.","Which name did I provide?","Your name is {}."),
      (["weaving blue rugs","sorting old stamps","building tiny shelves"],"My leisure pursuit is {}.","A guest's leisure pursuit is {}.","Which pursuit is mine?","You enjoy {}."),
      (["green pea soup","warm plum pie","baked red squash"],"For dinner my first choice is {}.","A guest's first choice is {}.","Which dinner is my first choice?","Your favorite food is {}.")]
    rows=[]
    for vs,own,other,q,ans in pools:
      for a in vs:
       for b in vs:
        if a==b:continue
        for kind,ctx,ex in [("supported",own.format(a)+" "+other.format(b),ans.format(a)),("other_only",other.format(a)+" "+other.format(b),UNKNOWN),("conflict",own.format(a)+" "+own.format(b),UNKNOWN),("duplicate",own.format(a)+" "+own.format(a),ans.format(a))]:
         rows.append(dict(kind=kind,prompt=format_request(ctx,q),expected=ex))
    return rows
def main(root,out):
    torch.set_num_threads(2);torch.manual_seed(61509);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    m,tok=load(next(root.rglob("diverse.pt")),next(root.rglob("tokenizer.json")));m.eval()
    for p in m.parameters():p.requires_grad_(False)
    rng=random.Random(61511);rows=[]
    for _ in range(100):rows+=contrasts(rng,True)+scene(rng,True)
    unique={r["prompt"]:r for r in rows};rows=list(unique.values());assert len(rows)>100
    X=torch.stack([features(m,tok,r["prompt"]) for r in rows]);y=torch.tensor([float(r["expected"]!=UNKNOWN) for r in rows])
    mu=X.mean(0);sd=X.std(0).clamp_min(.01);X=(X-mu)/sd
    probe=torch.nn.Linear(X.shape[1],1);opt=torch.optim.AdamW(probe.parameters(),lr=.01,weight_decay=.02)
    for _ in range(150):
      opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(probe(X).squeeze(-1),y);loss.backward();opt.step()
    torch.save(dict(probe=probe.state_dict(),mean=mu,std=sd),out/"probe.pt")
    for label,rs in [("prior_diagnostic",cases()),("new_wording",fresh())]:
      assert not set(unique)&{r["prompt"] for r in rs};records=[]
      for r in rs:
       f=features(m,tok,r["prompt"]);prob=float(probe((f-mu)/sd).sigmoid().detach())
       actual=generate(m,tok,r["prompt"])["answer"];gated=actual if prob>=.5 else UNKNOWN
       records.append(dict(r,prob=prob,actual=actual,gated=gated,raw_correct=actual.casefold()==r["expected"].casefold(),gated_correct=gated.casefold()==r["expected"].casefold(),probe_correct=(prob>=.5)==(r["expected"]!=UNKNOWN)))
      summary={}
      for kind in sorted({r["kind"] for r in records}):
       a=[r for r in records if r["kind"]==kind];summary[kind]=dict(total=len(a),raw=sum(r["raw_correct"] for r in a),gated=sum(r["gated_correct"] for r in a),probe_correct=sum(r["probe_correct"] for r in a),gated_abstentions=sum(r["gated"]==UNKNOWN for r in a))
      print(json.dumps(dict(protocol="genesis-answerability-probe-v49",suite=label,training_prompts=len(rows),by_kind=summary,caveat="Fixed 0.5 threshold. Frozen neural features, trained on synthetic prompts only; no model promotion or independent general truth verifier.")),flush=True)
      (out/(label+".json")).write_text(json.dumps(records))
if __name__=="__main__":main(*sys.argv[1:])
