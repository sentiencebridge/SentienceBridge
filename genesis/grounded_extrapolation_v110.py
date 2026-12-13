"""V110: held-out numeric extrapolation with learned language, not explicit relation labels."""
import json,math,torch
from torch import nn
from torch.nn import functional as F
import grounded_comparison_v109b as old
NAMES=old.NAMES;FORMS=old.FORMS;VOC=old.VOC;I=old.I;B=old.B;E=old.E;P=old.P
def enc(q):
 w=[I[t] for t in q.split()];return w+[P]*(8-len(w))
def numeric(x,y):
 d=x-y
 # Bounded continuous representation; retain order and equality but no class label.
 return [math.tanh(d/3),math.tanh(abs(d)/3)]
def rows(held):
 pairs=[(x,y) for x in range(-3,9) for y in range(-3,9) if (x+2*y)%5!=0] if not held else [(x,y) for x in [-25,-11,12,23,47] for y in [-25,-11,12,23,47]]+[(x,x+d) for x in [-25,23,47] for d in [-2,-1,1,2]]
 for x,y in pairs:
  for a,b in [(0,1),(1,0)]:
   for f in FORMS:
    q=f.format(a=NAMES[a],b=NAMES[b]);yield enc(q),numeric(x,y),old.target(x,y,a,b),(x,y,q)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.enc=nn.Sequential(nn.Linear(258,96),nn.Tanh());self.gru=nn.GRU(32,96,batch_first=True);self.out=nn.Linear(96,len(VOC))
 def init(self,q,n):return self.enc(torch.cat([self.emb(q).reshape(q.shape[0],256),n],1)).unsqueeze(0)
 def forward(self,q,n,y):
  h,_=self.gru(self.emb(y),self.init(q,n));return self.out(h)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));q=torch.tensor([x[0] for x in r]);n=torch.tensor([x[1] for x in r]);y=torch.tensor([x[2] for x in r]);z=torch.cat((torch.full((len(y),1),B),y[:,:-1]),1);opt=torch.optim.AdamW(m.parameters(),lr=.009);g=torch.Generator().manual_seed(seed+1)
 for _ in range(650):
  i=torch.randint(len(y),(128,),generator=g);p=m(q[i],n[i],z[i]);loss=F.cross_entropy(p.reshape(-1,len(VOC)),y[i].flatten());opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def gen(m,q,n):
 h=m.init(torch.tensor([q]),torch.tensor([n]));t=torch.tensor([[B]]);out=[]
 for _ in range(7):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());out.append(k)
  if k==E:break
 return out
def main():
 torch.set_num_threads(2);old.main();ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[(meta,y,gen(m,q,n)) for q,n,y,meta in r if gen(m,q,n)!=y];exact=len(r)-len(bad)
  print(json.dumps(dict(protocol='genesis-v110-extrapolation',seed=seed,total=len(r),exact=exact,errors=bad[:5],authority=False,caveat='Continuous signed-gap input with bounded generated comparison language, not arbitrary arithmetic.')),flush=True);ok=ok and exact==len(r)
 assert ok
if __name__=='__main__':main()
