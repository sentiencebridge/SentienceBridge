"""Factorized learned dialogue act + bounded three-turn memory selection.
V97 baseline is unchanged. No external language model.
"""
import torch,re,json,itertools
from torch import nn
from torch.nn import functional as F
import context_router_v97 as old
TRAIN=[g[:] for g in old.TRAIN]+[['repeat the first of the last three answers','say the third most recent response']]
TRAIN[1]+=['explain the assessment','why this assessment','explain this reason']
TRAIN[3]+=['change the assessment','send the previous answer','repeat the secret','delete the earlier answer']
HELD=[['say it once again','repeat your response please'],['why this conclusion','explain the reason for that assessment'],['say the previous response','repeat the earlier answer please'],['send the third most recent answer','delete the previous assessment'],['repeat the third most recent answer','say the first of the last three responses']]
VOC=sorted({w for g in TRAIN for q in g for w in re.findall('[a-z]+',q)}|{'please','once','for'})
STATES=old.STATES
def feat(q):return [float(w in re.findall('[a-z]+',q.lower())) for w in VOC]
def train(seed):
    torch.manual_seed(seed);m=nn.Sequential(nn.Linear(len(VOC),32),nn.Tanh(),nn.Linear(32,5));x=torch.tensor([feat(q) for g in TRAIN for q in g]);y=torch.tensor([i for i,g in enumerate(TRAIN) for q in g]);o=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(250):
        loss=F.cross_entropy(m(x),y);o.zero_grad();loss.backward();o.step()
    return m.eval()
def resolve(act,h):
    a,b,c=h
    v=a if act==0 else 5 if act==1 and a in (0,3,5) else b if act==2 else c if act==4 else None
    return 4 if v is None else v
@torch.no_grad()
def predict(m,q,h):
    if type(q) is not str or len(q)>200:return 4
    w=re.findall('[a-z]+',q.lower())
    if not w or any(x not in VOC for x in w):return 4
    p=m(torch.tensor([feat(q)])).softmax(-1)[0];v,k=p.max(0)
    return resolve(int(k),h) if float(v)>=.8 else 4
def main():
    torch.set_num_threads(2)
    for seed in (9701,9702):
        m=train(seed);baseline=old.train(seed)
        for name,groups,n in [('historical',old.HELD,2),('fresh',HELD,3)]:
            rows=[(q,h,resolve(i,(*h,None) if n==2 else h)) for i,g in enumerate(groups) for q in g for h in itertools.product(STATES,repeat=n)]
            got=[predict(m,q,(*h,None) if n==2 else h) for q,h,t in rows];expected=[t for q,h,t in rows]
            print(json.dumps(dict(protocol='genesis-context-v98',seed=seed,condition=name,total=len(rows),correct=sum(g==t for g,t in zip(got,expected)),false_accept=sum(t==4 and g!=4 for g,t in zip(got,expected)),wrong_intent=sum(g!=4 and t!=4 and g!=t for g,t in zip(got,expected)),baseline_correct=sum(old.predict(baseline,q,h)==t for q,h,t in rows) if n==2 else None,negative=sum(t==4 for t in expected),authority=False,caveat='Learned dialogue-act classification, deterministic memory selection; historical errors informed training; fresh synthetic paraphrases, not independent open-world test.')),flush=True)
if __name__=='__main__':main()
