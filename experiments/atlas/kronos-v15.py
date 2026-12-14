"""Kronos V15: learned language-conditioned retrieval across studio/garden observations."""
import sys,json,subprocess,torch,math
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v15.mjs')),sys.argv[1]],text=True,timeout=90))
# All word types in vocabulary observed in train except deliberate held paraphrase words.
vocab={w:i+1 for i,w in enumerate(sorted({w for r in data['train'] for w in r['text'].split()}|{'tell','me','of'}))}
def pack(rows):
 t=torch.tensor([[vocab.get(w,0) for w in r['text'].split()]+[0]*(16-len(r['text'].split())) for r in rows])
 x=torch.tensor([r['events'] for r in rows]).long();i=torch.tensor([r['index'] for r in rows]);p=torch.tensor([r['property'] for r in rows]);y=torch.tensor([r['label'] for r in rows]);return t,x,i,p,y
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(vocab)+1,24,padding_idx=0);self.q=nn.GRU(24,32,batch_first=True);self.index=nn.Linear(32,6);self.prop=nn.Linear(32,3);self.key=nn.Embedding(6,24);self.query=nn.Linear(32,24);self.value=nn.Linear(2+6+3+5,32);self.head=nn.Linear(64,14)
 def forward(self,t,x,ablate=False):
  h=self.q(self.emb(t))[0];q=h[torch.arange(len(t)),t.ne(0).sum(1).clamp_min(1)-1];s=self.query(q)@self.key.weight.T/24**.5
  v=torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float()
  w=s.softmax(1);w=torch.full_like(w,1/6) if ablate else w;ctx=(w[:,:,None]*self.value(v)).sum(1);return self.head(torch.cat((q,ctx),1)),s,self.prop(q)
def upper(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(40):
  m=(lo+hi)/2;tail=sum(math.comb(n,k)*m**k*(1-m)**(n-k) for k in range(e+1))
  if tail>.05:lo=m
  else:hi=m
 return hi
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
# Pilot/confirm use the held paraphrase form, so final test is a fresh episode split, not untouched wording.
for seed in (15101,15102):
 torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 t,x,i,p,y=pack(data['train']);g=torch.Generator().manual_seed(seed+1)
 for step in range(1000):
  ids=torch.randint(len(t),(48,),generator=g);z,s,pr=m(t[ids],x[ids]);loss=F.cross_entropy(z,y[ids])+F.cross_entropy(s,i[ids])+F.cross_entropy(pr,p[ids]);opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def measure(name,threshold=0,ablate=False):
  t,x,i,p,y=pack(data[name]);z,s,pr=m(t,x,ablate);ix=s.argmax(1);pp=pr.argmax(1);a=z.argmax(1);confidence=torch.stack([v.softmax(1).max(1).values for v in (z,s,pr)]).min(0).values
  # Independent checker verifies the proposed memory property only, not correctness of interpretation.
  v=x[torch.arange(len(x)),ix];valid=((v[:,0]==0)&(pp<2))|((v[:,0]==1)&(pp==2));oracle=torch.where(pp==0,v[:,1],torch.where(pp==1,6+v[:,2],9+v[:,3]))
  keep=(confidence>=threshold)&valid&(a==oracle);correct=(a==y)&(ix==i)&(pp==p);n=int(keep.sum());err=int((keep&~correct).sum())
  return dict(n=len(y),answer_correct=int((a==y).sum()),retrieval_correct=int((ix==i).sum()),property_correct=int((pp==p).sum()),joint_correct=int(correct.sum()),accepted=n,errors=err,upper=upper(err,n))
 opts=[(v,measure('pilot',v)) for v in (.4,.5,.6,.7,.8,.9,.95)]
 eligible=[(v,r) for v,r in opts if r['accepted']>=40 and r['errors']==0];chosen=max(eligible,key=lambda x:x[1]['accepted'])[0] if eligible else None
 conf=measure('confirm',chosen) if chosen is not None else None;confirmed=bool(conf and conf['upper']<=.075)
 report=dict(protocol='kronos-v15',seed=seed,held=measure('held'),memory_ablated=measure('held',ablate=True),threshold=chosen,confirmation=conf,confirmed=confirmed,selective_held=measure('held',chosen) if confirmed else None,authority=False,ingestion=False,scope='studio colors/shapes and garden daylight; held color-shape combinations; held wording visible during calibration, no general-language claim')
 print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),vocab=vocab),out/f'multidomain-{seed}.pt')
