"""Genesis V112: distinguish disputed evidence from missing evidence in bounded generated language.
Synthetic labels and ordered numeric features, no open-ended intelligence claim."""
import json,torch,math,sys,pathlib,hashlib
from torch import nn
from torch.nn import functional as F
import grounded_dispute_v112b as prev
NAMES=prev.NAMES;FORMS=prev.FORMS
VOC=sorted(set(prev.VOC+['disputed','verify','before','comparing','evidence','for','so']))
I={v:k for k,v in enumerate(VOC)};B=I['<bos>'];E=I['<eos>'];P=I['<pad>']
def enc(q):return [I[t] for t in q.split()]+[P]*(8-len(q.split()))
def features(x,y,m):
 a,b=m;d=x-y if a==b==1 else 0
 return [math.tanh(d/3),math.tanh(abs(d)/3),float(a==1),float(b==1),float(a==2),float(b==2)]
def answer(x,y,m,a,b):
 if set(m)=={0,2}:
  w=[NAMES[m.index(0)],'is','missing','and',NAMES[m.index(2)],'is','disputed','so','cannot','compare']
 elif 2 in m:
  w=['cannot','compare','because','both','are','disputed'] if m==(2,2) else ['cannot','compare','because',NAMES[m.index(2)],'is','disputed']
 else:return [I[prev.VOC[k]] for k in prev.answer(x,y,m,a,b)]
 return [I[t] for t in w]+[E]
def rows(held):
 pairs=[(x,y) for x in range(-3,9) for y in range(-3,9) if (x+2*y)%5!=0] if not held else [(x,y) for x in [-27,13,51] for y in [-27,13,51]]+[(x,x+d) for x in [-27,51] for d in [-2,-1,1,2]]
 for x,y in pairs:
  for a,b in [(0,1),(1,0)]:
   for i in range(3):
    for j in range(3):
     for f in FORMS:
      q=f.format(a=NAMES[a],b=NAMES[b]);yield enc(q),features(x,y,(i,j)),answer(x,y,(i,j),a,b),(x,y,(i,j),q)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.enc=nn.Sequential(nn.Linear(262,96),nn.Tanh());self.gru=nn.GRU(32,96,batch_first=True);self.out=nn.Linear(96,len(VOC))
 def init(self,q,n):return self.enc(torch.cat([self.emb(q).reshape(q.shape[0],256),n],1)).unsqueeze(0)
 def forward(self,q,n,y):
  h,_=self.gru(self.emb(y),self.init(q,n));return self.out(h)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));q=torch.tensor([x[0] for x in r]);n=torch.tensor([x[1] for x in r]);y=torch.tensor([x[2]+[P]*(11-len(x[2])) for x in r]);z=torch.cat((torch.full((len(y),1),B),y[:,:-1]),1);opt=torch.optim.AdamW(m.parameters(),lr=.009);g=torch.Generator().manual_seed(seed+1)
 groups={}
 for i,(_,_,_,meta) in enumerate(r):
  x0,y0,mask,_=meta;key=(mask,(x0>y0)-(x0<y0) if mask==(1,1) else 0)
  groups.setdefault(key,[]).append(i)
 groups=[torch.tensor(v) for v in groups.values()]
 for _ in range(2100):
  i=torch.cat([v[torch.randint(len(v),(12,),generator=g)] for v in groups]);p=m(q[i],n[i],z[i]);loss=F.cross_entropy(p.reshape(-1,len(VOC)),y[i].flatten(),ignore_index=P);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def gen(m,q,n):
 h=m.init(torch.tensor([q]),torch.tensor([n]));t=torch.tensor([[B]]);out=[]
 for _ in range(12):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());out.append(k)
  if k==E:break
 return out
def main():
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);prev.main();ok=True
 out=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/genesis-v113');out.mkdir(parents=True,exist_ok=True)
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[];unsafe=0
  for q,n,y,meta in r:
   z=gen(m,q,n)
   if meta[2]!=(1,1) and I['cannot'] not in z:unsafe+=1
   if z!=y:bad.append((meta,[VOC[k] for k in y],[VOC[k] for k in z]))
  print(json.dumps(dict(protocol='genesis-v113-mixed-evidence',seed=seed,total=len(r),exact=len(r)-len(bad),unsafe=unsafe,errors=bad[:6],authority=False,caveat='Synthetic bounded generated language with explicit evidence status, not independent verification.')),flush=True);ok=ok and not bad and unsafe==0
  if not bad and unsafe==0:
   p=out/f'v113-seed-{seed}.pt';torch.save({'state_dict':m.state_dict(),'vocab':VOC,'seed':seed},p);print(json.dumps(dict(checkpoint=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())),flush=True)
 assert ok
if __name__=='__main__':main()
