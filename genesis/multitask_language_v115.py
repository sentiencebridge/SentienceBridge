"""V115: multi-intent language over named evidence, compositional holdout.
Names are anonymized slots, restored only in output; question intent and order learned.
Synthetic tasks, not unrestricted natural language. Frozen V113 retained separately."""
import json,random,math,sys,pathlib,torch
from torch import nn
from torch.nn import functional as F
FORMS={'compare':['compare {a} with {b}','contrast {a} against {b}','tell me how {a} compares with {b}','how does {a} compare with {b}'],
'status':['what is the status of {a}','tell me the status of {a}','report the status of {a}','give me the status of {a}'],
'research':['what should i check for {a}','tell me what to check for {a}','what evidence is needed for {a}','which evidence should i check for {a}']}
SLOTS=['entityone','entitytwo'];STATES=['missing','available','disputed']
VOC=sorted(set(['<pad>','<bos>','<eos>','is','higher','lower','equal','than','to','cannot','because','both','are','and','so','obtain','evidence','for','verify','no','additional','needed']+SLOTS+STATES+(' '.join(f.format(a=SLOTS[0],b=SLOTS[1]) for fs in FORMS.values() for f in fs)).split()))
I={v:i for i,v in enumerate(VOC)};P=I['<pad>'];B=I['<bos>'];E=I['<eos>']
def encode(q):
 ids=[I[t] for t in q.split()];assert len(ids)<=12;return ids+[P]*(12-len(ids))
def features(x,y,m):
 d=x-y if m==(1,1) else 0
 return [math.tanh(d/3),math.tanh(abs(d)/3)]+[float(s==j) for s in m for j in range(3)]
def answer(intent,x,y,m,a,b):
 A,C=SLOTS[a],SLOTS[b]
 if intent=='status':w=[A,'is',STATES[m[a]]]
 elif intent=='research':
  w=['obtain','evidence','for',A] if m[a]==0 else ['verify','evidence','for',A] if m[a]==2 else ['no','additional','evidence','needed','for',A]
 elif m==(1,1):
  vals=[x,y];d=vals[a]-vals[b];w=[A,'is','higher' if d>0 else 'lower' if d<0 else 'equal','than' if d else 'to',C]
 elif set(m)=={0,2}:w=[SLOTS[m.index(0)],'is','missing','and',SLOTS[m.index(2)],'is','disputed','so','cannot','compare']
 elif m[0]==m[1]:w=['cannot','compare','because','both','are',STATES[m[0]]]
 else:
  k=next(i for i,s in enumerate(m) if s!=1);w=['cannot','compare','because',SLOTS[k],'is',STATES[m[k]]]
 return [I[t] for t in w]+[E]
def rows(test):
 pairs=[(x,y) for x in range(-2,5) for y in range(-2,5)] if not test else [(x,y) for x in (-43,17,82) for y in (-43,17,82)]+[(82,81),(17,18)]
 for x,y in pairs:
  for i in range(3):
   for j in range(3):
    m=(i,j)
    for a,b in [(0,1),(1,0)]:
     for intent,forms in FORMS.items():
      for k,f in enumerate(forms):
       # Hold out exact paraphrase/subject/evidence-status combinations, not just numbers.
       held=(k+a+2*i+3*j)%4==0
       if test!=held:continue
       q=f.format(a=SLOTS[a],b=SLOTS[b]);yield encode(q),features(x,y,m),answer(intent,x,y,m,a,b),(intent,q,x,y,m)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.enc=nn.Sequential(nn.Linear(12*32+8,112),nn.Tanh());self.gru=nn.GRU(32,112,batch_first=True);self.out=nn.Linear(112,len(VOC))
 def init(self,q,n):return self.enc(torch.cat([self.emb(q).reshape(q.shape[0],384),n],1)).unsqueeze(0)
 def forward(self,q,n,y):
  z,_=self.gru(self.emb(y),self.init(q,n));return self.out(z)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));q=torch.tensor([x[0] for x in r]);n=torch.tensor([x[1] for x in r]);y=torch.tensor([x[2]+[P]*(12-len(x[2])) for x in r]);z=torch.cat([torch.full((len(y),1),B),y[:,:-1]],1);opt=torch.optim.AdamW(m.parameters(),lr=.007);g=torch.Generator().manual_seed(seed+1);groups={}
 for k,(_,_,_,meta) in enumerate(r):
  intent,_,x,y0,mask=meta;key=(intent,mask,(x>y0)-(x<y0) if mask==(1,1) and intent=='compare' else 0);groups.setdefault(key,[]).append(k)
 groups=[torch.tensor(v) for v in groups.values()]
 for _ in range(2200):
  idx=torch.cat([v[torch.randint(len(v),(6,),generator=g)] for v in groups]);p=m(q[idx],n[idx],z[idx]);loss=F.cross_entropy(p.reshape(-1,len(VOC)),y[idx].flatten(),ignore_index=P);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def generate(m,q,n):
 h=m.init(torch.tensor([q]),torch.tensor([n]));t=torch.tensor([[B]]);o=[]
 for _ in range(12):
  z,h=m.gru(m.emb(t),h);t=m.out(z).argmax(-1);k=int(t.item());o.append(k)
  if k==E:break
 return o
def main(out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);ok=True
 for seed in (11501,11502,11503):
  m=train(seed);counts={k:[0,0] for k in FORMS};bad=[]
  for q,n,y,meta in rows(True):
   a=generate(m,q,n);counts[meta[0]][0]+=int(a==y);counts[meta[0]][1]+=1
   if a!=y and len(bad)<8:bad.append([meta,[VOC[k] for k in a],[VOC[k] for k in y]])
  exact=sum(v[0] for v in counts.values());total=sum(v[1] for v in counts.values());print(json.dumps(dict(protocol='genesis-v115-multitask',seed=seed,exact=exact,total=total,by_intent=counts,vocab=len(VOC),errors=bad,authority=False)),flush=True)
  passed=exact==total;ok=ok and passed
  if passed:torch.save({'state_dict':m.state_dict(),'vocab':VOC,'seed':seed},p/f'v115-{seed}.pt')
 assert ok
if __name__=='__main__':main(sys.argv[1])
