"""Genesis V111: learned uncertainty language under missing evidence.
Hold out entire numeric ranges and question/state combinations; no external tools."""
import math,json,torch
from torch import nn
from torch.nn import functional as F
import grounded_extrapolation_v110 as prev
NAMES=prev.NAMES;FORMS=prev.FORMS
VOC=sorted(set(prev.VOC+['cannot','compare','because','missing','both','are','and']))
I={v:k for k,v in enumerate(VOC)};B=I['<bos>'];E=I['<eos>'];P=I['<pad>']
def enc(q):
 w=[I[t] for t in q.split()];return w+[P]*(8-len(w))
def features(x,y,m):
 a,b=m;d=x-y if a and b else 0
 return [math.tanh(d/3),math.tanh(abs(d)/3),float(a),float(b)]
def answer(x,y,m,a,b):
 if m==(0,0):w=['cannot','compare','because','both','are','missing']
 elif not m[0]:w=['cannot','compare','because','alpha','is','missing']
 elif not m[1]:w=['cannot','compare','because','beta','is','missing']
 else:
  v=[x,y];rel='higher' if v[a]>v[b] else 'lower' if v[a]<v[b] else 'equal';w=[NAMES[a],'is',rel,'to' if rel=='equal' else 'than',NAMES[b]]
 return [I[t] for t in w]+[E]
def rows(held):
 pairs=[(x,y) for x in range(-3,9) for y in range(-3,9) if (x+2*y)%5!=0] if not held else [(x,y) for x in [-19,12,42] for y in [-19,12,42]]+[(x,x+d) for x in [-19,42] for d in [-2,-1,1,2]]
 for x,y in pairs:
  for a,b in [(0,1),(1,0)]:
   for m in [(1,1),(1,0),(0,1),(0,0)]:
    for f in FORMS:
     q=f.format(a=NAMES[a],b=NAMES[b]);yield enc(q),features(x,y,m),answer(x,y,m,a,b),(x,y,m,q)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.enc=nn.Sequential(nn.Linear(260,96),nn.Tanh());self.gru=nn.GRU(32,96,batch_first=True);self.out=nn.Linear(96,len(VOC))
 def init(self,q,n):return self.enc(torch.cat([self.emb(q).reshape(q.shape[0],256),n],1)).unsqueeze(0)
 def forward(self,q,n,y):
  h,_=self.gru(self.emb(y),self.init(q,n));return self.out(h)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));q=torch.tensor([x[0] for x in r]);n=torch.tensor([x[1] for x in r]);y=torch.tensor([x[2]+[P]*(7-len(x[2])) for x in r]);z=torch.cat((torch.full((len(y),1),B),y[:,:-1]),1);opt=torch.optim.AdamW(m.parameters(),lr=.009);g=torch.Generator().manual_seed(seed+1)
 groups={}
 for i,(_,_,_,meta) in enumerate(r):
  x0,y0,mask,_=meta;key=(mask,(x0>y0)-(x0<y0) if mask==(1,1) else 0)
  groups.setdefault(key,[]).append(i)
 groups=[torch.tensor(v) for v in groups.values()]
 for _ in range(1500):
  i=torch.cat([v[torch.randint(len(v),(24,),generator=g)] for v in groups]);p=m(q[i],n[i],z[i]);loss=F.cross_entropy(p.reshape(-1,len(VOC)),y[i].flatten(),ignore_index=P);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def gen(m,q,n):
 h=m.init(torch.tensor([q]),torch.tensor([n]));t=torch.tensor([[B]]);out=[]
 for _ in range(8):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());out.append(k)
  if k==E:break
 return out
def main():
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);prev.main();ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[];missing=wrong_missing=0
  for q,n,y,meta in r:
   z=gen(m,q,n);miss=meta[2]!=(1,1);missing+=miss;wrong_missing+=miss and z!=y
   if z!=y:bad.append((meta,' '.join(VOC[k] for k in y),' '.join(VOC[k] for k in z)))
  exact=len(r)-len(bad);print(json.dumps(dict(protocol='genesis-v111b-uncertainty',seed=seed,total=len(r),exact=exact,missing=missing,wrong_missing=wrong_missing,errors=bad[:6],authority=False,caveat='Bounded autoregressive language over explicit observed masks; no open-ended confidence or reasoning claim.')),flush=True);ok=ok and exact==len(r) and wrong_missing==0
 assert ok
if __name__=='__main__':main()
