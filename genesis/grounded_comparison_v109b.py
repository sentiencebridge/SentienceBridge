"""Genesis V109: compositional grounded comparison language, independent of game content.
Hold out complete fact-value pairs; preserve V108 and all historical retention.
"""
import json,torch
from torch import nn
from torch.nn import functional as F
import grounded_npc_v108 as prev
# Numeric grounding preserves the ordered nature of quantities without supplying a relation label.
NAMES=['alpha','beta'];VALUES=['zero','one','two','three','four','five']
FORMS=['compare {a} with {b}','contrast {a} against {b}','is {a} above {b}','tell me how {a} compares with {b}']
VOC=sorted(set(['<pad>','<bos>','<eos>','is','higher','lower','equal','than','to']+NAMES+VALUES+' '.join(FORMS).replace('{a}','').replace('{b}','').split()))
I={v:k for k,v in enumerate(VOC)};B=I['<bos>'];E=I['<eos>'];P=I['<pad>']
def enc(x,y,q):
 w=[I[VALUES[x]],I[VALUES[y]]]+[I[t] for t in q.split()]
 return w+[P]*(10-len(w))
def target(x,y,a,b):
 v=[x,y];rel='higher' if v[a]>v[b] else 'lower' if v[a]<v[b] else 'equal'
 return [I[t] for t in [NAMES[a],'is',rel,'to' if rel=='equal' else 'than',NAMES[b],'<eos>']]
def rows(held):
 for x in range(6):
  for y in range(6):
   # diagonal equal cases are all learned from other diagonal states; two unseen equal pairs.
   if ((x+2*y)%5==0)!=held:continue
   for a,b in [(0,1),(1,0)]:
    for k,f in enumerate(FORMS):
     q=f.format(a=NAMES[a],b=NAMES[b]);yield enc(x,y,q),target(x,y,a,b),(x,y,q)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.enc=nn.Sequential(nn.Linear(260,96),nn.Tanh());self.gru=nn.GRU(32,96,batch_first=True);self.out=nn.Linear(96,len(VOC))
 def init(self,x):
  lookup=torch.zeros(len(VOC),device=x.device)
  for i,v in enumerate(VALUES):lookup[I[v]]=i/5
  nums=lookup[x[:,:2]];diff=nums[:,0]-nums[:,1]
  numeric=torch.stack([nums[:,0],nums[:,1],diff,diff.abs()],1)
  q=self.emb(x[:,2:]).reshape(len(x),256)
  return self.enc(torch.cat([q,numeric],1)).unsqueeze(0)
 def forward(self,x,y):
  h,_=self.gru(self.emb(y),self.init(x));return self.out(h)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));x=torch.tensor([x for x,_,_ in r]);y=torch.tensor([y for _,y,_ in r]);z=torch.cat((torch.full((len(y),1),B),y[:,:-1]),1);opt=torch.optim.AdamW(m.parameters(),lr=.009)
 for _ in range(650):
  p=m(x,z);loss=F.cross_entropy(p.reshape(-1,len(VOC)),y.flatten());opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def gen(m,x):
 h=m.init(torch.tensor([x]));t=torch.tensor([[B]]);out=[]
 for _ in range(7):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());out.append(k)
  if k==E:break
 return out
def main():
 torch.set_num_threads(2);prev.main();ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[];examples=[]
  for x,y,meta in r:
   g=gen(m,x);s=' '.join(VOC[k] for k in g if k!=E)
   if g!=y:bad.append(dict(case=meta,expected=' '.join(VOC[k] for k in y if k!=E),got=s))
   if len(examples)<4:examples.append(dict(case=meta,answer=s))
  n=len(r)-len(bad);print(json.dumps(dict(protocol='genesis-v109b-grounded-comparison',seed=seed,total=len(r),exact=n,examples=examples,errors=bad[:10],authority=False,caveat='Numeric scalar and signed-gap features, learned autoregressive output; synthetic bounded comparison language; held-out fact combinations and reversed references; no open-ended language claim.')),flush=True);ok=ok and n/len(r)>=.90
 assert ok
if __name__=='__main__':main()
