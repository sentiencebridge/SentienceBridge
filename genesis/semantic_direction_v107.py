"""V107 learns operation, ordinal, and reference direction from tokens.
The bounded grammar is an authorization boundary, not the semantic predictor.
"""
import json,re,torch
from torch import nn
from torch.nn import functional as F
import semantic_composition_v106b as old
OPS=old.OPS;ORD=old.ORD;DIRECTIONS=[('end','latest'),('start','beginning')]
FORMS=['{v} answer number {o} from the {d}','{v} response number {o} from the {d}','please {v} answer number {o} from the {d}']
HELD=['please {v} response number {o} from the {d} again','{v} answer number {o} from the {d} again']
VOC=sorted(set(' '.join(FORMS+HELD).replace('{v}','').replace('{o}','').replace('{d}','').split())|{x for g in OPS+ORD+DIRECTIONS for x in g})
IDX={w:i+1 for i,w in enumerate(VOC)}
def tokens(q):
 if type(q) is not str or len(q)>200:return None
 q=q.lower().strip()
 if not re.fullmatch(r'(?:please )?(?:repeat|recall|quote|explain|clarify|interpret) (?:answer|response) number (?:[a-z]+|[1-8]) from the (?:end|latest|start|beginning)(?: again)?',q):return None
 w=q.split()
 if any(x not in IDX for x in w) or not any(x in sum(ORD,()) for x in w):return None
 return [IDX[x] for x in w]+[0]*(16-len(w))
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC)+1,32,padding_idx=0);self.op=nn.Linear(32,2);self.pos=nn.Linear(32,8);self.direction=nn.Linear(32,2)
 def forward(self,x):
  h=self.emb(x).sum(1);return self.op(h),self.pos(h),self.direction(h)
def rows(held=False):
 for a,g in enumerate(OPS):
  for vi,v in enumerate(g):
   for i,og in enumerate(ORD):
    for oi,o in enumerate(og):
     for d,dg in enumerate(DIRECTIONS):
      for di,dw in enumerate(dg):
       withheld=(i+vi+oi+a+d+di)%5==0
       if withheld!=held:continue
       forms=FORMS+HELD if held else FORMS+[t+' again' for t in FORMS]
       for t in forms:yield t.format(v=v,o=o,d=dw),(a,i,d)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows());x=torch.tensor([tokens(q) for q,_ in r]);y=torch.tensor([y for _,y in r]);opt=torch.optim.AdamW(m.parameters(),lr=.015)
 for _ in range(340):
  p=m(x);loss=sum(F.cross_entropy(z,y[:,i]) for i,z in enumerate(p));opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def parse(m,q):
 t=tokens(q)
 if t is None:return None
 p=[z.softmax(-1).max(-1) for z in m(torch.tensor([t]))]
 return tuple(int(i) for _,i in p) if min(float(v) for v,_ in p)>=.8 else None
def recall_address(parsed,n):
 if parsed is None or type(n) is not int or not 0<=n<=8:return None
 a,i,d=parsed
 if i>=n:return None
 return (a,i if d==0 else n-1-i)
def main():
 torch.set_num_threads(2);old.main();ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[(q,y,parse(m,q)) for q,y in r if parse(m,q)!=y];correct=len(r)-len(bad);address=0
  for q,y in r:
   z=parse(m,q)
   for n in range(9):
    target=(y[0],y[1] if y[2]==0 else n-1-y[1]) if y[1]<n else None
    address+=recall_address(z,n)==target
  neg=['send answer number 1 from the end','repeat answer number 9 from the start','repeat answer number end from the end','explain answer number 2 from the middle','do not repeat answer number 3 from the start']
  safe=all(parse(m,q) is None for q in neg)
  gate=correct==len(r) and address==9*len(r) and safe;ok=ok and gate
  print(json.dumps(dict(protocol='genesis-v107-direction',seed=seed,total=len(r),correct=correct,address_total=9*len(r),address_correct=address,negative=len(neg),safe=safe,errors=bad[:8],authority=False,caveat='Bounded grammar, learned three semantic heads, no unrestricted generation.')),flush=True)
 assert ok
if __name__=='__main__':main()
