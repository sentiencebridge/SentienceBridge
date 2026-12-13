"""V106 learned compositional semantic parser, separate read-only validation.
No ordinal one-hot inputs: token embeddings learned from supervised query examples.
"""
import itertools,json,re,torch
from torch import nn
from torch.nn import functional as F
import context_address_v105 as v105
OPS=[('repeat','recall','quote'),('explain','clarify','interpret')]
ORD=v105.ORD
FORMS=['{v} the {o} most recent answer','{v} your {o} most recent response','{v} response number {o} from the end']
HELD=['please {v} the {o} most recent response','{v} answer number {o} from the end again']
VOC=sorted(set(' '.join(FORMS+HELD).replace('{v}','').replace('{o}','').split())|{x for g in OPS+ORD for x in g})
IDX={w:i for i,w in enumerate(VOC)}
def tokens(q):
 if type(q) is not str or len(q)>200:return None
 w=q.lower().strip().split()
 if not re.fullmatch(r'(?:please )?(?:repeat|recall|quote|explain|clarify|interpret) (?:the |your )?(?:(?:[a-z]+|[1-8]) most recent (?:answer|response)|(?:answer|response) number (?:[a-z]+|[1-8]) from the end)(?: again)?',q.lower().strip()):return None
 if any(x not in IDX for x in w) or len(w)>16:return None
 return [IDX[x]+1 for x in w]+[0]*(16-len(w))
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC)+1,32,padding_idx=0);self.act=nn.Linear(32,2);self.pos=nn.Linear(32,8)
 def forward(self,x):
  h=self.emb(x).sum(1);return self.act(h),self.pos(h)
def rows(held=False):
 for a,g in enumerate(OPS):
  for vi,v in enumerate(g):
   for i,og in enumerate(ORD):
    for oi,o in enumerate(og):
     withheld=(i+vi+oi+a)%4==0
     if held:
      if not withheld:continue
      forms=FORMS+HELD
     else:
      if withheld:continue
      forms=FORMS+[('please '+t) for t in FORMS]+[(t+' again') for t in FORMS]
     for t in forms:yield t.format(v=v,o=o),a,i
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows());x=torch.tensor([tokens(q) for q,_,_ in r]);y=torch.tensor([a for _,a,_ in r]);z=torch.tensor([i for _,_,i in r]);opt=torch.optim.AdamW(m.parameters(),lr=.015)
 for _ in range(320):
  a,b=m(x);loss=F.cross_entropy(a,y)+F.cross_entropy(b,z);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def parse(m,q):
 t=tokens(q)
 if t is None:return None
 a,b=m(torch.tensor([t]));av,ai=a.softmax(-1).max(-1);bv,bi=b.softmax(-1).max(-1)
 return (int(ai),int(bi)) if min(float(av),float(bv))>=.8 else None
def main():
 torch.set_num_threads(2);v105.main()
 ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[(q,a,i,parse(m,q)) for q,a,i in r if parse(m,q)!=(a,i)];correct=len(r)-len(bad)
  negatives=['send the fourth most recent answer','repeat the ninth most recent answer','explain the first and second most recent answer','do not repeat the fifth most recent answer','quote answer number 0 from the end']
  assert all(parse(m,q) is None for q in negatives)
  print(json.dumps(dict(protocol='genesis-v106b-composition',seed=seed,total=len(r),correct=correct,negative=len(negatives),errors=bad[:12],authority=False,caveat='Learned token embeddings and factorized heads on bounded grammar; no open-ended explanation generation.')),flush=True)
  ok=ok and correct==len(r)
 assert ok
if __name__=='__main__':main()
