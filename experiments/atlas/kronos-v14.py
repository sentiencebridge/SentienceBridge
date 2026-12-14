"""V9: question-conditioned attention over replay verified Hestia episodes.
Supervised event addressing; learned relation head. No persistent ingestion."""
import sys,json,subprocess,math,torch
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v14.mjs')),sys.argv[1]],text=True,timeout=90))
def tensors(rows):
 return torch.tensor([r['features'] for r in rows]),torch.tensor([r['question'] for r in rows]),torch.tensor([r['label'] for r in rows])
vocab=torch.load(next(Path(sys.argv[4]).rglob('query-10101.pt')),weights_only=True)['vocab']
def encode(rows):
 return torch.tensor([[vocab.get(w,0) for w in r['text'].split()]+[0]*(24-len(r['text'].split())) for r in rows])
splits={k:(*tensors(v),encode(v)) for k,v in data.items()}
class Reader(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;self.key=nn.Embedding(6,16);self.query=nn.Embedding(6,16);self.head=nn.Sequential(nn.Linear(6,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))
 def forward(self,x,q,ablate=False):
  keys=self.key(x[:,:,2].long());scores=self.query(q[:,:2])@keys.transpose(1,2)/4
  weights=scores.softmax(-1)
  if self.kind=='oracle':weights=F.one_hot(q[:,:2],6).float()
  if self.kind=='last_only':weights=F.one_hot(torch.full_like(q[:,:2],5),6).float()
  v=weights@x[:,:,:2]
  if ablate:v=v.clone();v[:,0]=0
  # Question selects plant; learned comparison uses both values and their difference.
  v=v.gather(2,q[:,2,None,None].expand(-1,2,1)).squeeze(-1)
  a,b=v[:,0],v[:,1];d=b-a
  z=self.head(torch.stack((a,b,d,d.abs(),d.square(),q[:,2].float()),1))
  return z,scores
def bound(e,n):
 if not n or e==n:return 1.
 lo,hi=0.,1.
 for _ in range(45):
  mid=(lo+hi)/2;tail=sum(math.comb(n,k)*mid**k*(1-mid)**(n-k) for k in range(e+1))
  if tail>.05:lo=mid
  else:hi=mid
 return hi
import hashlib
class LanguageQuery(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(vocab)+1,32,padding_idx=0);self.rnn=nn.GRU(32,48,batch_first=True,bidirectional=True);self.attn=nn.Linear(96,3);self.heads=nn.ModuleList([nn.Linear(96,k) for k in (6,6,2)])
 def forward(self,t):
  h=self.rnn(self.emb(t))[0];w=self.attn(h).masked_fill(t[:,:,None]==0,-1e4).softmax(1);v=torch.einsum('btk,btd->bkd',w,h);return [head(v[:,i]) for i,head in enumerate(self.heads)]
ORD=['first','second','third','fourth','fifth','sixth']
# Token role labels are training supervision, not a parser at inference.
ROLE={**{w:i+1 for i,w in enumerate(ORD)},'a':7,'b':8,'compare':9,'change':9,'why':10,'explain':10,'predict':10,'not':10}
def examples(rows,mode):
 out=[]
 for i,r in enumerate(rows):
  a,b,p=r['question'];e,l=ORD[a],ORD[b];n='ab'[p]
  good=[r['text'],f'between the {e} and {l} trials how did plant {n} change',f'for plant {n} compare the {e} trial with the {l} trial'] if mode=='train' else [r['text'],f'what change between the {e} and {l} trials for plant {n}']
  if mode=='train':
   bad=[f'compare plant {n} from the {e} trial to the {e} trial',f'compare plant {n} from the {l} trial to the {e} trial',f'compare plant a and plant b between the {e} and {l} trials',f'compare the {e} and {l} trials',f'compare plant {n} from the trial to the {l} trial',f'plant {n} from the {e} trial to the {l} trial',f'predict plant {n} from the {e} to the {l} trial',f'compare plant {n} from the {e} to the {l} trial and explain why',f'do not compare plant {n} from the {e} to the {l} trial',f'compare plant {n} from the {e} to the {l} trial and compare plant {n}']
  elif mode=='confirm':
   bad=[f'how did plant {n} change from the {l} trial to the {e} trial',f'compare plant a and plant b from the {e} to the {l} trial',f'what change from the {e} trial to the {l} trial',f'compare plant {n} from the {e} to the {e} trial',f'plant {n} between the {e} and {l} trials',f'compare plant {n} from the {e} to the {l} trial and predict',f'not compare plant {n} between the {e} and {l} trials']
  else:
   bad=[f'between the {l} and {e} trials how did plant {n} change',f'what change for plant a and plant b from the {e} to the {l} trial',f'from the {e} trial to the {l} trial what change',f'for plant {n} compare the {l} trial with the {l} trial',f'compare plant {n} between the {e} and seventh trials',f'from the {e} trial to the {l} trial plant {n}',f'compare plant {n} between the {e} and {l} trials and why',f'compare plant {n} from the {e} to the {l} trial not',f'compare plant {n} between the {e} and {l} trials and compare']
  out.extend((i,r,t,1,r['available'],True) for t in good)
  out.extend((i,r,t,0,r['available'],False) for t in bad)
  out.append((i,r,good[0],0,r['cut'],True))
 return out
sets={k:examples(v,'train' if k=='train' else 'confirm' if k in ('pilot','confirm') else 'held') for k,v in data.items()}
sv={w:i+2 for i,w in enumerate(sorted({w for _,_,t,_,_,_ in sets['train'] for w in t.split()}))}
def stensor(rows):
 return torch.tensor([[sv.get(w,1) for w in t.split()]+[0]*(32-len(t.split())) for _,_,t,_,_,_ in rows])
def tags(rows):
 return torch.tensor([[ROLE.get(w,0) for w in t.split()]+[-100]*(32-len(t.split())) for _,_,t,_,_,_ in rows])
class Intent(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(sv)+2,32,padding_idx=0);self.rnn=nn.GRU(32,48,batch_first=True,bidirectional=True);self.tag=nn.Linear(96,11);self.intent=nn.Linear(96,1)
 def forward(self,t):
  h=self.rnn(self.emb(t))[0];mask=t.ne(0);return self.tag(h),self.intent(h.masked_fill(~mask[:,:,None],-1e4).max(1).values).squeeze(1)
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);root=Path(sys.argv[3]);qroot=Path(sys.argv[4])
import importlib.util
spec=importlib.util.spec_from_file_location('bridge',sys.argv[5]);bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge);broot=Path(sys.argv[6])
for seed,prior_seed,qseed,gseed in ((14101,9091,10101,11503),(14102,9092,10102,11504)):
 torch.manual_seed(seed);m=Intent();opt=torch.optim.AdamW(m.parameters(),lr=.003)
 p=next(root.rglob(f'attention-{prior_seed}.pt'));qp=next(qroot.rglob(f'query-{qseed}.pt'));bp=next(broot.rglob(f'bridge-{gseed}-transfer.pt'));pins=[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp,bp)]
 reader=Reader('attention');reader.load_state_dict(torch.load(p,weights_only=True)['state']);reader.eval()
 qc=torch.load(qp,weights_only=True);assert qc['reader_sha256']==pins[0];legacy=LanguageQuery();legacy.load_state_dict(qc['state']);legacy.eval()
 bc=torch.load(bp,weights_only=True);decoder=bridge.BridgeDecoder(bc['dim']);decoder.load_state_dict(bc['state']);decoder.eval()
 t=stensor(sets['train']);tag=tags(sets['train']);y=torch.tensor([v for _,_,_,_,_,v in sets['train']]).float();g=torch.Generator().manual_seed(seed+1)
 pos=torch.where(y==1)[0];neg=torch.where(y==0)[0]
 for step in range(800):
  ids=torch.cat((pos[torch.randint(len(pos),(24,),generator=g)],neg[torch.randint(len(neg),(24,),generator=g)]));z,s=m(t[ids]);loss=F.cross_entropy(z.flatten(0,1),tag[ids].flatten(),ignore_index=-100)+F.binary_cross_entropy_with_logits(s,y[ids]);opt.zero_grad();loss.backward();opt.step()
 @torch.no_grad()
 def measure(name,threshold):
  rows=sets[name];x,q,truth=tensors([r for _,r,_,_,_,_ in rows]);t=stensor(rows);y=torch.tensor([v for _,_,_,v,_,_ in rows]).bool()
  scores,logit=m(t);tag_pred=scores.argmax(-1);prob=logit.sigmoid();valid=[];queries=[]
  for i,(_,_,_,_,available,_) in enumerate(rows):
   roles=tag_pred[i][t[i]!=0].tolist();times=[v-1 for v in roles if 1<=v<=6];plants=[v-7 for v in roles if v in (7,8)]
   ok=roles.count(9)==1 and 10 not in roles and len(times)==2 and len(plants)==1 and times[0]<times[1] and all(v in available for v in times) and not bool((t[i]==1).any())
   valid.append(ok);queries.append([*times,*plants] if ok else [0,1,0])
  pred=torch.tensor(queries);valid=torch.tensor(valid);z,_=reader(x,pred);r=z.argmax(1);joint=(pred==q).all(1)&(r==truth)
  pre=(prob>=threshold)&valid;ids=torch.where(pre)[0];generated=decoder.generate(pred[ids],r[ids]) if len(ids) else []
  gen_ok=torch.zeros(len(rows),dtype=torch.bool);verified=torch.zeros_like(gen_ok);mutation_rejected=0;mutation_n=0
  # Independent deterministic relation and sentence checker; no benchmark truth used in gate.
  def verify(i,seq):
   a,b,p=pred[i].tolist();d=float(x[i,b,p]-x[i,a,p]);rel=0 if d<0 else 2 if d>0 else 1
   if int(r[i])!=rel:return False
   actual=bridge.canonical(seq);tokens=[bridge.WORDS[v] for v in actual]
   phrase=['decreased'] if rel==0 else ['remained','unchanged'] if rel==1 else ['increased']
   return tokens==['plant','ab'[p],*phrase,'from','the',ORD[a],'trial','to','the',ORD[b],'trial','.','<end>']
  for i,v in zip(ids.tolist(),generated):
   verified[i]=verify(i,v);gen_ok[i]=bridge.canonical(v)==bridge.expected(q[i].tolist(),int(truth[i]))
   if verified[i]:
    for pos,alt in [(1,bridge.IX['ab'[1-int(pred[i,2])]]),(2,bridge.IX['increased' if int(r[i])!=2 else 'decreased'])]:
     mutated=list(v);mutated[pos]=alt;mutation_n+=1;mutation_rejected+=int(not verify(i,mutated))
  keep=pre&verified
  bad=keep&(~y|~joint|~gen_ok);badclusters={rows[i][0] for i in torch.where(bad)[0].tolist()};nclusters=len(data[name])
  return dict(supported_n=int(y.sum()),unsupported_n=int((~y).sum()),supported_accepted=int((keep&y).sum()),joint_correct=int((keep&y&joint).sum()),generated_exact=int((keep&y&gen_ok).sum()),unsupported_accepted=int((keep&~y).sum()),accepted_errors=int(bad.sum()),missing_accepted=sum(bool(keep[i]) for i,row in enumerate(rows) if row[5] and not row[3]),clusters=nclusters,error_clusters=len(badclusters),cluster_upper=bound(len(badclusters),nclusters),preverify_accepted=int(pre.sum()),verifier_rejected=int((pre&~verified).sum()),mutation_n=mutation_n,mutation_rejected=mutation_rejected,structure_only_unsupported=int((valid&~y).sum()),intent_only_unsupported=int(((prob>=threshold)&~y).sum()))
 options=[(v,measure('pilot',v)) for v in (.5,.7,.8,.9,.95,.98,.99)]
 eligible=[(v,r) for v,r in options if r['supported_accepted']>=192 and r['accepted_errors']==0]
 chosen=max(eligible,key=lambda p:p[1]['supported_accepted'])[0] if eligible else None
 confirm=measure('confirm',chosen) if chosen is not None else None;confirmed=bool(confirm and confirm['cluster_upper']<=.025 and confirm['accepted_errors']==0 and confirm['supported_accepted']>=192)
 held=measure('held',chosen if chosen is not None else .99);paraphrase=measure('paraphrase',chosen if chosen is not None else .99)
 report=dict(protocol='kronos-v14',seed=seed,threshold=chosen,confirmation=confirm,confirmed=confirmed,held=held,paraphrase=paraphrase,authority=False,ingestion=False,scope='supervised operator/argument tags, explicit role-count and availability guards, independent deterministic arithmetic and output verification, frozen V9/V39; narrow synthetic benchmark, not general semantic verification')
 print(json.dumps(report),flush=True);assert pins==[hashlib.sha256(v.read_bytes()).hexdigest() for v in (p,qp,bp)]
 torch.save(dict(state=m.state_dict(),vocab=sv,prior_pins=pins),out/f'intent-{seed}.pt')
