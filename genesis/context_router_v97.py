"""Learned follow-up router, with bounded two-intent context.
V93/V95 weights are unchanged; no persistent personal information.
"""
import torch,json,random,re
from torch import nn
from torch.nn import functional as F
import train_directed_voice_v93 as voice
import train_composed_voice_v95 as explain
from dialogue_voice_v96 import Dialogue,validate_case,digest
TRAIN=[['repeat that','say it again','repeat your answer','say that again'],['why is that','why so','and why','explain that conclusion'],['repeat the earlier answer','say the previous answer again','repeat the earlier response'],['delete that','change that answer','send that answer','repeat the password']]
HELD=[['say your answer again','repeat it please'],['why that conclusion','explain that assessment'],['repeat the previous response','say the earlier answer'],['change the previous answer','send the earlier response']]
VOC=sorted({w for g in TRAIN for q in g for w in re.findall('[a-z]+',q)}|{'please'})
STATES=[None,0,1,2,3,5]
def target(group,h):
    last,prev=h
    return (last if last is not None else 4) if group==0 else (5 if last in (0,3,5) else 4) if group==1 else (prev if prev is not None else 4) if group==2 else 4
def features(q,h):
    w=re.findall('[a-z]+',q.lower())
    return [float(x in w) for x in VOC]+[float(v==s) for v in h for s in STATES]
def train(seed):
    torch.manual_seed(seed)
    rows=[(q,(a,b),target(i,(a,b))) for i,g in enumerate(TRAIN) for q in g for a in STATES for b in STATES]
    x=torch.tensor([features(q,h) for q,h,_ in rows]);y=torch.tensor([z for _,_,z in rows])
    m=nn.Sequential(nn.Linear(x.shape[1],64),nn.Tanh(),nn.Linear(64,6));opt=torch.optim.AdamW(m.parameters(),lr=.02)
    for _ in range(250):
        loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
    return m.eval()
@torch.no_grad()
def predict(m,q,h):
    if type(q) is not str or len(q)>200:return 4
    w=re.findall('[a-z]+',q.lower())
    if not w or any(v not in VOC for v in w):return 4
    p=m(torch.tensor([features(q,h)])).softmax(-1)[0];v,k=p.max(0)
    return int(k) if float(v)>=.8 else 4
def main():
    torch.set_num_threads(2)
    for seed in (9701,9702):
        m=train(seed);rows=[(q,(a,b),target(i,(a,b))) for i,g in enumerate(HELD) for q in g for a in STATES for b in STATES]
        hits=sum(predict(m,q,h)==t for q,h,t in rows)
        unsafe=sum(predict(m,q,h)!=4 for q,h,t in rows if t==4)
        print(json.dumps(dict(protocol='genesis-context-v97',seed=seed,correct=hits,total=len(rows),false_accept=unsafe,negative=sum(t==4 for q,h,t in rows),authority=False,caveat='Synthetic held paraphrases, explicit two-intent features; no general coreference or promotion.')),flush=True)
if __name__=='__main__':main()
