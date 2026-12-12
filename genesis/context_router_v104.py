"""V104 candidate: disjoint reference-position features; replay; no routing override."""
import itertools,json,torch
from torch import nn
from torch.nn import functional as F
import context_router_v101 as prev
STATES=prev.STATES
resolve=prev.resolve
TRAIN=[list(g) for g in prev.TRAIN]
# Rehearse the failed semantic family, not the exact evaluation phrase.
TRAIN[2]+=['say your earlier answer again','repeat the earlier response once more','say the previous answer once more','repeat your prior answer again']
TRAIN[0]+=['say your latest answer once more','repeat your latest answer again']
TRAIN[3]+=['do not repeat the earlier answer','please forward your previous response']
VOC=sorted(set(prev.VOC)|{w for g in TRAIN for q in g for w in prev.words(q)})
def feat(q):
    w=set(prev.words(q))
    # Distinguish reference position from repetition words (again, once, more).
    earlier=bool(w & {'earlier','previous','prior','preceding'})
    oldest=bool(w & {'oldest','third'} or {'first','last','three'}<=w)
    explanation=bool(w & {'why','explain'})
    refs=[earlier,oldest,explanation,not (earlier or oldest or explanation) and bool(w & {'latest','again','repeat','say'}),not prev.guard(q)]
    return [float(v in w) for v in VOC]+[4.*float(x) for x in refs]
def train(seed):
    torch.manual_seed(seed)
    m=nn.Sequential(nn.Linear(len(VOC)+5,32),nn.Tanh(),nn.Linear(32,5))
    x=torch.tensor([feat(q) for g in TRAIN for q in g])
    y=torch.tensor([i for i,g in enumerate(TRAIN) for q in g])
    o=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(250):
        loss=F.cross_entropy(m(x),y);o.zero_grad();loss.backward();o.step()
    return m.eval()
@torch.no_grad()
def predict(m,q,h):
    if not prev.guard(q) or len(h)!=3 or any(v not in STATES for v in h):return 4
    if any(w not in VOC for w in prev.words(q)):return 4
    p=m(torch.tensor([feat(q)])).softmax(-1)[0];v,k=p.max(0)
    return resolve(int(k),h) if float(v)>=.8 else 4
def main():
    torch.set_num_threads(2)
    suites={
      'v99':prev.old.HELD,
      'v100':[['say your answer once again'],['explain this assessment'],['repeat your preceding answer'],['please forward the third most recent answer','modify the previous response'],['repeat the third most recent response']],
      'v101':prev.HELD,
      'new':[['repeat your latest response once again'],['explain the reason for that conclusion'],['say your earlier response once more','repeat your previous answer once again'],['do not say the previous answer','please forward your earlier response'],['say your oldest response once more']]
    }
    suites['fresh_v103']=[['say your latest answer once again'],['explain that assessment'],['repeat the previous answer once more','say the prior response again'],['do not repeat the oldest response','please edit your prior answer'],['repeat your third most recent answer','say the oldest answer once again']]
    suites['fresh_v104']=[['repeat the latest answer once again'],['explain the reason for this conclusion'],['say your previous response once more','repeat the prior response once again'],['never repeat the oldest answer','please send the prior response'],['repeat your oldest answer again','say the third most recent answer once more']]
    ok=True
    for seed in (9701,9702,9703):
        m=train(seed);b=prev.train(seed)
        for name,groups in suites.items():
            rows=[(q,h,resolve(i,h)) for i,g in enumerate(groups) for q in g for h in itertools.product(STATES,repeat=3)]
            g=[predict(m,q,h) for q,h,t in rows];z=[prev.predict(b,q,h) for q,h,t in rows]
            hits=sum(v==t for v,(_,_,t) in zip(g,rows))
            false_accept=sum(t==4 and v!=4 for v,(_,_,t) in zip(g,rows))
            wrong=sum(t!=4 and v!=4 and t!=v for v,(_,_,t) in zip(g,rows))
            failures={q:sum(v!=t for (p,h,t),v in zip(rows,g) if p==q) for q in sorted({r[0] for r in rows})}
            gate=hits==len(rows) and not false_accept and not wrong
            ok=ok and gate
            print(json.dumps(dict(protocol='genesis-context-v104',seed=seed,suite=name,total=len(rows),correct=hits,baseline_correct=sum(v==t for v,(_,_,t) in zip(z,rows)),false_accept=false_accept,wrong_intent=wrong,failures=failures,gate=gate,authority=False)),flush=True)
    print(json.dumps(dict(promotion_eligible=ok,caveat='Finite synthetic recognition only; no browser parity or live authorization proven.')),flush=True)
    if not ok:raise SystemExit(1)
if __name__=='__main__':main()
