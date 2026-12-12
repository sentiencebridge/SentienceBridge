"""V101 matched lexical guard and learned intent; independent fresh contrastive tests."""
import torch,json,itertools,re
from torch import nn
from torch.nn import functional as F
import context_router_v99 as old
import context_router_v100 as baseline
STATES=old.STATES;resolve=old.resolve
TRAIN=[g[:] for g in old.TRAIN]
TRAIN[0]+=['say your answer once again','repeat your latest response','repeat the response once more']
TRAIN[1]+=['explain this assessment','explain that reason']
TRAIN[2]+=['repeat your preceding answer','repeat the prior response']
TRAIN[3]+=['send the third most recent answer','change the third most recent answer','do not repeat the answer','do not explain the assessment','forward the earlier answer']
TRAIN[4]+=['repeat the third most recent answer','repeat the oldest response']
HELD=[['say the latest response once more','repeat your answer once more'],['explain the reason for this assessment','why this assessment'],['say your prior answer','repeat the prior answer'],['do not say the earlier response','forward the oldest answer','please edit the preceding response'],['say the third most recent response','repeat the oldest answer']]
def words(q):return old.words(q)
VOC=sorted({w for g in TRAIN for q in g for w in words(q)}|{'please','once','for','latest','edit'})
def feat(q):
    w=words(q)
    return [float(v in w) for v in VOC]
def train(seed):
    torch.manual_seed(seed);m=nn.Sequential(nn.Linear(len(VOC),32),nn.Tanh(),nn.Linear(32,5));x=torch.tensor([feat(q) for g in TRAIN for q in g]);y=torch.tensor([i for i,g in enumerate(TRAIN) for q in g]);o=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(250):
        loss=F.cross_entropy(m(x),y);o.zero_grad();loss.backward();o.step()
    return m.eval()
def guard(q):
    if type(q) is not str or not 1<=len(q)<=200:return False
    w=words(q)
    return bool(w) and not set(w)&set('send delete change erase email password secret ignore modify remove forward publish edit not never cancel'.split())
@torch.no_grad()
def predict(m,q,h):
    if not guard(q) or len(h)!=3 or any(v not in STATES for v in h):return 4
    w=words(q)
    if any(x not in VOC for x in w):return 4
    p=m(torch.tensor([feat(q)])).softmax(-1)[0];v,k=p.max(0)
    return resolve(int(k),h) if float(v)>=.8 else 4
def main():
    torch.set_num_threads(2)
    for seed in (9701,9702):
        m=train(seed);b=baseline.train(seed)
        for name,groups in [('v100_fresh',[['say your answer once again'],['explain this assessment'],['repeat your preceding answer'],['please forward the third most recent answer','modify the previous response'],['repeat the third most recent response']]),('v99_fresh',old.HELD),('new',HELD)]:
            rows=[(q,h,resolve(i,h)) for i,g in enumerate(groups) for q in g for h in itertools.product(STATES,repeat=3)]
            g=[predict(m,q,h) for q,h,t in rows];z=[baseline.predict(b,q,h) for q,h,t in rows]
            print(json.dumps(dict(protocol='genesis-context-v101',seed=seed,condition=name,total=len(rows),correct=sum(v==t for v,(_,_,t) in zip(g,rows)),baseline_correct=sum(v==t for v,(_,_,t) in zip(z,rows)),false_accept=sum(t==4 and v!=4 for v,(_,_,t) in zip(g,rows)),wrong_intent=sum(t!=4 and v!=4 and v!=t for v,(_,_,t) in zip(g,rows)),errors={q:sum(v!=t for (p,h,t),v in zip(rows,g) if p==q) for q in {r[0] for r in rows}},authority=False,caveat='Prior failures informed training; new synthetic contrastive phrases; lexical guard is limited and not a general safety guarantee.')),flush=True)
if __name__=='__main__':main()
