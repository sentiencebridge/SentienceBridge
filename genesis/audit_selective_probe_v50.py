"""Calibrate frozen V49 answerability probe on prior diagnostic; test new contrast sets.
https://proceedings.mlr.press/v97/geifman19a.html
https://aclanthology.org/2020.findings-emnlp.117/
"""
import json,sys,itertools
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from train_answerability_probe_v49 import features
from train_answerability_balance import UNKNOWN

def cases():
    pools=[
    (["Faru Leno","Mavi Turo","Seki Vanu"],"I introduce myself as {}.","A visitor introduces themselves as {}.","What do I call myself?","Your name is {}."),
    (["polishing brass bells","carving wooden cups","folding linen napkins"],"In my free time I enjoy {}.","A visitor enjoys {}.","What is my pastime?","You enjoy {}."),
    (["roasted golden carrots","cold peach soup","baked ginger pears"],"The dish I favor is {}.","A visitor favors {}.","What is my favored dish?","Your favorite food is {}.")]
    for vs,own,other,q,ans in pools:
      for a,b in itertools.permutations(vs,2):
       for k,c,e in [('supported',own.format(a)+' '+other.format(b),ans.format(a)),('missing',other.format(a)+' '+other.format(b),UNKNOWN),('conflict',own.format(a)+' '+own.format(b),UNKNOWN),('repeat',own.format(a)+' '+own.format(a),ans.format(a))]:
        yield dict(kind=k,prompt=format_request(c,q),expected=e)
def stats(rows,t):
    out=[]
    for r in rows:
      g=r['actual'] if r['prob']>=t else UNKNOWN
      out.append(dict(r,gated=g,correct=g.casefold()==r['expected'].casefold(),wrong_answer=g.casefold()!=UNKNOWN.casefold() and g.casefold()!=r['expected'].casefold()))
    return dict(total=len(out),correct=sum(r['correct'] for r in out),wrong_answer=sum(r['wrong_answer'] for r in out),abstain=sum(r['gated'].casefold()==UNKNOWN.casefold() for r in out))
def main(mroot,proot,out):
    mroot,proot,out=map(Path,(mroot,proot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,tok=load(next(mroot.rglob('diverse.pt')),next(mroot.rglob('tokenizer.json')))
    ck=torch.load(next(proot.rglob('probe.pt')),map_location='cpu',weights_only=True)
    probe=torch.nn.Linear(len(ck['mean']),1);probe.load_state_dict(ck['probe']);probe.eval()
    cal=json.loads(next(proot.rglob('prior_diagnostic.json')).read_text())
    # Predeclared cost: wrong confident answer costs 2, correct answer earns 1, abstention errors cost 0.
    thresholds=[0,.25,.5,.75,.9,.95,1]
    ranked=[(stats(cal,t),t) for t in thresholds]
    selected=max(ranked,key=lambda x:(x[0]['correct']-2*x[0]['wrong_answer'],x[0]['correct'],-x[1]))[1]
    records=[]
    for r in cases():
      f=features(m,tok,r['prompt'])
      with torch.no_grad():prob=float(probe((f-ck['mean'])/ck['std']).sigmoid())
      actual=generate(m,tok,r['prompt'])['answer'];records.append(dict(r,actual=actual,prob=prob))
    assert not {r['prompt'] for r in cal}&{r['prompt'] for r in records}
    report=dict(protocol='genesis-selective-probe-v50',threshold=selected,calibration=[dict(threshold=t,**s) for s,t in ranked],heldout={str(t):stats(records,t) for t in [0,.5,selected]},by_kind={k:stats([r for r in records if r['kind']==k],selected) for k in sorted({r['kind'] for r in records})},caveat='Prior inspected diagnostic for calibration; new synthetic wording and values, repeated contrast pairs; threshold optimizes arbitrary experimental error cost, not guaranteed truth or safety.')
    print(json.dumps(report),flush=True);(out/'report.json').write_text(json.dumps(dict(report=report,records=records),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
