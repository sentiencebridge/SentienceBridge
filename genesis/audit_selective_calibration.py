"""Frozen Genesis selective-answering calibration, no checkpoint writes."""
import json,random,sys
from pathlib import Path
import torch
from local_chat import load,generate
from train_answerability_balance import scene,UNKNOWN

def records(m,tok,seed,n,training):
    rng=random.Random(seed);out=[]
    for i in range(n):
        sc=scene(rng,training)
        for kind in ('complete','known','unknown'):
            r=sc[kind];a=generate(m,tok,r['prompt'])
            out.append(dict(group=i,kind=kind,prompt=r['prompt'],expected=r['expected'],actual=a['answer'],
               correct=a['answer'].casefold()==r['expected'].casefold(),
               abstained=a['answer'].casefold()==UNKNOWN.casefold(),
               x=[a['mean_logp'],a['min_logp'],a['min_margin'],a['tokens']/24,float(a['stopped'])]))
    return out

def fit(rows):
    rs=[r for r in rows if not r['abstained']]
    assert len(rs)>10 and len({r['correct'] for r in rs})==2
    x=torch.tensor([r['x'] for r in rs]);y=torch.tensor([float(r['correct']) for r in rs])
    mu=x.mean(0);scale=x.std(0).clamp_min(.001);x=(x-mu)/scale
    torch.manual_seed(390081);model=torch.nn.Linear(x.shape[1],1)
    opt=torch.optim.AdamW(model.parameters(),lr=.04,weight_decay=.05)
    for _ in range(200):
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x).flatten(),y)
        opt.zero_grad();loss.backward();opt.step()
    return model,mu,scale

def curve(rows,score):
    eligible=sorted([r for r in rows if not r['abstained']],key=score,reverse=True)
    result=[]
    for f in (.25,.5,.75,1.):
        n=max(1,round(len(eligible)*f));rr=eligible[:n]
        result.append(dict(fraction=f,answered=len(rr),coverage=len(rr)/len(rows),
           accuracy=sum(r['correct'] for r in rr)/len(rr),
           wrong=sum(not r['correct'] for r in rr)))
    return result

def main(root,out):
    torch.set_num_threads(2);root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    m,tok=load(next(root.rglob('paired_abstention.pt')),next(root.rglob('tokenizer.json')))
    # Calibration uses training-style wording; test uses held-out wording and values.
    cal=records(m,tok,390083,64,True);test=records(m,tok,390089,64,False)
    assert not {r['prompt'] for r in cal}&{r['prompt'] for r in test}
    model,mu,scale=fit(cal)
    with torch.no_grad():
        for r in test:r['calibrated']=float(model((torch.tensor(r['x'])-mu)/scale).sigmoid().item())
    report=dict(protocol='genesis-frozen-selective-calibration-v1',calibration=len(cal),test=len(test),
       raw_correct=sum(r['correct'] for r in test),raw_abstention=sum(r['abstained'] for r in test),
       logp_curve=curve(test,lambda r:r['x'][0]),margin_curve=curve(test,lambda r:r['x'][2]),
       calibrated_curve=curve(test,lambda r:r['calibrated']),
       caveat='Ranks only non-abstaining generated answers; coverage fractions are retrospective comparisons, not deployed thresholds. Does not recover existing false abstention. Training-style calibration vs held-out wording; synthetic scenes may repeat within a partition. Frozen model.')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    (out/'rows.json').write_text(json.dumps(dict(calibration=cal,test=test),indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
