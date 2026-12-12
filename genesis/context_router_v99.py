"""Matched V98 controls and explicit plural normalization, fresh paraphrase tests."""
import torch,re,json,itertools
from torch import nn
from torch.nn import functional as F
import context_router_v98 as old
STATES=old.STATES
resolve=old.resolve
TRAIN=[g[:] for g in old.TRAIN]
TRAIN[0]+=['repeat it once more','say your response again']
TRAIN[1]+=['explain the reason for this conclusion','why do you say that']
TRAIN[2]+=['repeat your earlier response','say the preceding answer']
TRAIN[3]+=['delete the responses','send the earlier answers','change the reason for that assessment']
TRAIN[4]+=['repeat the third most recent response','say the oldest of the last three answers']
HELD=[['say your latest answer again','repeat the response once more'],['explain this conclusion','why that assessment'],['repeat the preceding response','say the earlier answer once more'],['send the preceding response','change the third most recent answer'],['repeat the oldest of the last three responses','say the third most recent answer']]
def words(q):
    return [ {'responses':'response','answers':'answer'}.get(w,w) for w in re.findall('[a-z]+',q.lower())]
VOC=sorted({w for g in TRAIN for q in g for w in words(q)}|{'please','once','for','latest'})
def feat(q):return [float(w in words(q)) for w in VOC]
def train(seed):
    torch.manual_seed(seed);m=nn.Sequential(nn.Linear(len(VOC),32),nn.Tanh(),nn.Linear(32,5));x=torch.tensor([feat(q) for g in TRAIN for q in g]);y=torch.tensor([i for i,g in enumerate(TRAIN) for q in g]);o=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(250):
        loss=F.cross_entropy(m(x),y);o.zero_grad();loss.backward();o.step()
    return m.eval()
@torch.no_grad()
def predict(m,q,h):
    if type(q) is not str or not 1<=len(q)<=200 or len(h)!=3 or any(v not in STATES for v in h):return 4
    w=words(q)
    if not w or any(x not in VOC for x in w):return 4
    p=m(torch.tensor([feat(q)])).softmax(-1)[0];v,k=p.max(0)
    return resolve(int(k),h) if float(v)>=.8 else 4
def main():
    torch.set_num_threads(2)
    for seed in (9701,9702):
        m=train(seed);base=old.train(seed)
        for name,groups in [('historical',old.old.HELD),('v98_fresh',old.HELD),('new',HELD)]:
            rows=[(q,h,resolve(i,h)) for i,g in enumerate(groups) for q in g for h in itertools.product(STATES,repeat=3)]
            got=[predict(m,q,h) for q,h,t in rows];b=[old.predict(base,q,h) for q,h,t in rows];expected=[t for q,h,t in rows]
            failures={q:sum(g!=t for (p,h,t),g in zip(rows,got) if p==q) for group in groups for q in group}
            print(json.dumps(dict(protocol='genesis-context-v99',seed=seed,condition=name,total=len(rows),correct=sum(g==t for g,t in zip(got,expected)),baseline_correct=sum(g==t for g,t in zip(b,expected)),false_accept=sum(t==4 and g!=4 for g,t in zip(got,expected)),wrong_intent=sum(g!=4 and t!=4 and g!=t for g,t in zip(got,expected)),failures=failures,authority=False,caveat='Matched baseline; prior failures informed normalization and training; synthetic fresh phrases, no unrestricted language or promotion.')),flush=True)
if __name__=='__main__':main()
