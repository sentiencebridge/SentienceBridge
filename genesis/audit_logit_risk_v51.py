"""Frozen logit calibration and risk/coverage audit. No model changes.
https://proceedings.mlr.press/v97/geifman19a.html
"""
import json,sys,math
from pathlib import Path
import torch
from local_chat import load,generate
from train_answerability_probe_v49 import features
from train_answerability_balance import UNKNOWN
from audit_selective_probe_v50 import cases
def stats(rows,t):
    answered=[r for r in rows if r['logit']>=t and r['actual'].casefold()!=UNKNOWN.casefold()]
    correct=sum(r['actual'].casefold()==r['expected'].casefold() for r in answered)
    unknown=sum(r['expected']==UNKNOWN and (r['logit']<t or r['actual'].casefold()==UNKNOWN.casefold()) for r in rows)
    return dict(total=len(rows),answered=len(answered),wrong=len(answered)-correct,answer_accuracy=correct/len(answered) if answered else None,coverage=len(answered)/len(rows),total_correct=correct+unknown)
def main(mroot,proot,out):
    mroot,proot,out=map(Path,(mroot,proot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    m,tok=load(next(mroot.rglob('diverse.pt')),next(mroot.rglob('tokenizer.json')))
    ck=torch.load(next(proot.rglob('probe.pt')),map_location='cpu',weights_only=True)
    probe=torch.nn.Linear(len(ck['mean']),1);probe.load_state_dict(ck['probe']);probe.eval()
    def score(r):
        f=features(m,tok,r['prompt'])
        with torch.no_grad():v=float(probe((f-ck['mean'])/ck['std']))
        assert math.isfinite(v)
        return dict(r,logit=v)
    cal=[score(r) for r in json.loads(next(proot.rglob('prior_diagnostic.json')).read_text())]
    # Never use rounded probabilities as an all-reject threshold.
    candidates=sorted(set(r['logit'] for r in cal))
    feasible=[(stats(cal,t),t) for t in candidates if stats(cal,t)['coverage']>=.20 and stats(cal,t)['answer_accuracy']>=.80]
    threshold=max(feasible,key=lambda x:x[0]['coverage'])[1] if feasible else None
    # Previously inspected V50 structure but new question phrasing, no new weights.
    replacements={'What do I call myself?':'Which name belongs to me?','What is my pastime?':'Which activity is my own hobby?','What is my favored dish?':'Which dish would I personally choose?'}
    held=[]
    for r in cases():
        q=r['prompt']
        for old,new in replacements.items():q=q.replace(old,new)
        assert q!=r['prompt'];held.append(score(dict(r,prompt=q,actual=generate(m,tok,q)['answer'])))
    assert not {r['prompt'] for r in cal}&{r['prompt'] for r in held}
    report=dict(protocol='genesis-logit-risk-v51',feasible_threshold=threshold,calibration_raw=stats(cal,-math.inf),heldout_raw=stats(held,-math.inf),heldout_moderate=stats(held,0),heldout_all_reject=stats(held,math.inf),heldout_selected=stats(held,threshold) if threshold is not None else None,caveat='Empirical target 80% accuracy at 20% coverage, not a guarantee. Reused synthetic context families with changed questions; no deployment. If no feasible threshold, do not promote.')
    print(json.dumps(report),flush=True);(out/'report.json').write_text(json.dumps(dict(report=report,records=held),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
