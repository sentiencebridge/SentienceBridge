"""V131: frozen checkpoint memory stress test with fixed update budget and frozen gate."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root,reader_root,genroot=sys.argv[1:]
sys.path.insert(0,str(pathlib.Path(root)/'eden-source/experiments/games/eden'))
from interference_v39c import HardTrain
ep=next(pathlib.Path(edenroot).rglob('v39c-3701.pt'));pin=hashlib.sha256(ep.read_bytes()).hexdigest()
base=HardTrain();base.load_state_dict(torch.load(ep,weights_only=True));base.eval()
def episode(seed,n,length,rate=.35):
 g=torch.Generator().manual_seed(seed);initial=torch.randint(3,(n,),generator=g);current=initial.clone();previous=initial.clone();older=initial.clone();oldest=initial.clone();fourth=initial.clone();events=[]
 for t in range(length+1):
  v=initial if t==0 else torch.randint(3,(n,),generator=g);w=torch.zeros(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<(rate[t%len(rate)] if isinstance(rate,list) else rate)
  fourth=torch.where(w,oldest,fourth);oldest=torch.where(w,older,oldest);older=torch.where(w,previous,older);previous=torch.where(w,current,previous);current=torch.where(w,v,current);events.append(torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),w.float()[:,None]),1))
 return torch.stack(events,1),torch.stack((initial,current,(initial+current)%3,(current-initial)%3,previous,older,oldest,fourth),1)
class Consolidator(nn.Module):
 def __init__(self,extra=False):
  super().__init__();self.extra=extra;self.cell=copy.deepcopy(base.cell);self.head=nn.ModuleList([nn.Sequential(nn.Linear(32+16*extra,32),nn.Tanh(),nn.Linear(32,3)) for _ in range(8)])
 def forward(self,x,task):
  n=x.size(0);h=torch.zeros(n,2,16);prev=torch.zeros(n,16);prev2=torch.zeros(n,16);prev3=torch.zeros(n,16)
  for a in x.unbind(1):
   cand=self.cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16)
   with torch.no_grad():mask=(base.gate(a)>0)[:,:,None]
   if self.extra==3:prev3=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev2,prev3))
   if self.extra>=2:prev2=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,prev,prev2))
   if self.extra:prev=torch.where(a[:,3:4]>0,cand[:,1],torch.where(a[:,4:5]>0,h[:,1],prev))
   h=torch.where(mask,cand,h)
  return torch.stack([head(torch.cat([h.flatten(1)]+([prev] if self.extra else [])+([prev2] if self.extra>=2 else [])+([prev3] if self.extra==3 else []),1)) for head in self.head],1)[torch.arange(n),task]
# Content addressing: subject and relation key, independent frozen recurrent value representation.
# A bounded ledger supplies keys and validity; latest matching write is supervised.
class Reader(nn.Module):
 def __init__(self):
  super().__init__();self.subject=nn.Embedding(12,16);self.relation=nn.Embedding(4,16);self.read=nn.Linear(16,3);self.scale=nn.Parameter(torch.tensor(2.))
 def forward(self,bank,keys,valid,q):
  k=F.normalize(torch.cat((self.subject(keys[:,:,0]),self.relation(keys[:,:,1])),dim=-1),dim=-1)
  query=F.normalize(torch.cat((self.subject(q[:,0]),self.relation(q[:,1])),dim=-1),dim=-1)
  score=(k*query[:,None]).sum(-1)*self.scale.exp().clamp(max=100)-torch.arange(bank.shape[1]).float()[None]*.12
  a=score.masked_fill(~valid,-1e4).softmax(-1);return self.read((a[:,:,None]*bank).sum(1)),a
@torch.no_grad()
def history(cell,seed,n,length,rate,cap=32):
 g=torch.Generator().manual_seed(seed);bank=torch.zeros(n,cap,16);keys=torch.zeros(n,cap,2,dtype=torch.long);values=torch.zeros(n,cap,dtype=torch.long);valid=torch.zeros(n,cap,dtype=torch.bool);h=torch.zeros(n,2,16)
 for t in range(length+1):
  v=torch.randint(3,(n,),generator=g);s=torch.randint(12,(n,),generator=g);r=torch.randint(4,(n,),generator=g);w=torch.ones(n,dtype=torch.bool) if t==0 else torch.rand(n,generator=g)<rate
  a=torch.cat((F.one_hot(v,3).float(),torch.full((n,1),float(t==0)),(w&(t!=0)).float()[:,None]),1)
  cand=cell(a[:,None,:].expand(-1,2,-1).reshape(-1,5),h.reshape(-1,16)).reshape(-1,2,16);h=torch.where((base.gate(a)>0)[:,:,None],cand,h)
  bank=torch.where(w[:,None,None],torch.cat((h[:,1:2],bank[:,:-1]),1),bank);keys=torch.where(w[:,None,None],torch.cat((torch.stack((s,r),1)[:,None],keys[:,:-1]),1),keys);values=torch.where(w[:,None],torch.cat((v[:,None],values[:,:-1]),1),values);valid=torch.where(w[:,None],torch.cat((torch.ones(n,1,dtype=torch.bool),valid[:,:-1]),1),valid)
 return bank,keys,valid,values
def target(keys,valid,q):
 hit=(keys==q[:,None]).all(-1)&valid
 return hit.long().argmax(-1),hit.any(-1)
# Freeze V133 reader. Compare soft value mixing and hard-selected value decoding.
# Calibrate a similarity threshold on separate synthetic histories containing absent keys.
def similarity(r,keys,q,valid):
 k=F.normalize(torch.cat((r.subject(keys[:,:,0]),r.relation(keys[:,:,1])),dim=-1),dim=-1)
 z=F.normalize(torch.cat((r.subject(q[:,0]),r.relation(q[:,1])),dim=-1),dim=-1)
 return (k*z[:,None]).sum(-1).masked_fill(~valid,-1).max(-1).values
def query_batch(r,bk,ky,va,vs):
 q=torch.tensor(list(__import__('itertools').product(range(12),range(4))))
 rows=[]
 with torch.no_grad():
  for key in q:
   qq=key[None].expand(bk.size(0),-1);j,ok=target(ky,va,qq);z,a=r(bk,ky,va,qq);idx=a.argmax(1);hard=r.read(bk[torch.arange(len(idx)),idx]).argmax(1)
   rows.append(torch.stack([similarity(r,ky,qq,va),ok.float(),(idx==j).float(),(z.argmax(1)==vs[torch.arange(len(idx)),j]).float(),(hard==vs[torch.arange(len(idx)),j]).float()],1))
 return torch.cat(rows)

# Language-conditioned query router: learn subject and relation jointly; frozen Eden and Genesis.
sys.path.insert(0,str(pathlib.Path(root)/'genesis-source/genesis'))
from generative_v147 import LM,words,NAMES,PLACES
forms=['where is {n} now?','what is the current location of {n}?','tell me the current place of {n}.']
relwords=['current','home','previous','planned']
templates=['what is the {r} place of {n}?','tell me {n} {r} place.','the {r} location of {n} please.']
def prompt(n,r,f):return templates[f].format(n=NAMES[n],r=relwords[r])
vocab=sorted(set(w for n in range(8) for r in range(4) for f in range(2) for w in words(prompt(n,r,f))))
ix={w:i+1 for i,w in enumerate(vocab)}
def pack(qs):
 rows=[[ix.get(w,0) for w in words(q)] for q in qs];return torch.tensor([x+[0]*(12-len(x)) for x in rows])
class Query(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(ix)+1,32,padding_idx=0);self.s=nn.Linear(32,8);self.r=nn.Linear(32,4)
 def forward(self,x):
  h=self.emb(x).sum(1);return self.s(h),self.r(h)
reports=[]
for seed,gseed in ((11503,14701),(11504,14702)):
 torch.manual_seed(seed)
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'));rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{seed}.pt'));gp=next(pathlib.Path(genroot).rglob(f'g28-{gseed}.pt'));pins=[(x,hashlib.sha256(x.read_bytes()).hexdigest()) for x in (p,rp,gp)]
 m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 ck=torch.load(gp,weights_only=True);lm=LM(len(ck['vocab']),ck['dim'],ck['context']);lm.load_state_dict(ck['state']);lm.eval();vi={w:i for i,w in enumerate(ck['vocab'])}
 @torch.no_grad()
 def generate(q):
  ids=[2]+[vi.get(w,1) for w in words(q)]+[3];res=[]
  for _ in range(24):
   z=lm(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);res.append(ck['vocab'][k])
  return ' '.join(res)
 train=[(n,rr,f) for n in range(8) for rr in range(4) if (n+rr)%4!=0 for f in (0,1)]
 tx=[prompt(*t) for t in train]+[f'{NAMES[t[0]]} {relwords[t[1]]}' for t in train]+[f'{relwords[t[1]]} location {NAMES[t[0]]}' for t in train]
 x=pack(tx);s=torch.tensor([t[0] for t in train]*3);y=torch.tensor([t[1] for t in train]*3)
 q=Query();opt=torch.optim.Adam(q.parameters(),lr=.01)
 for step in range(400):
  z=x.clone();drop=torch.rand(z.shape)<.25;protected=torch.tensor([ix[k] for k in NAMES+relwords]);drop&=~torch.isin(z,protected);z[drop]=0
  a,b=q(z);loss=F.cross_entropy(a,s)+F.cross_entropy(b,y);opt.zero_grad();loss.backward();opt.step()
 q.eval();results={}
 # Each test query has separate held-out wording; relation-subject combinations partitioned.
 for name,rate,length in [('normal',.35,256),('sparse',.10,768),('initial_only',0.,128)]:
  bk,ky,va,vs=history(m.cell,13600+length,32,length,rate)
  count=dict(n=0,key_correct=0,guarded_reject=0,present=0,absent=0,correct_retrieval=0,correct_abstention=0,false_accept=0,held_n=0,held_correct=0,generated_n=0,generated_exact=0,unsupported_generated=0)
  with torch.no_grad():
   for n in range(8):
    for rr in range(4):
     a,b=q(pack([prompt(n,rr,2)]));key=torch.stack((a.argmax(1),b.argmax(1)),1).expand(32,-1);gold=torch.tensor([n,rr])[None].expand(32,-1)
     j,ok=target(ky,va,gold);_,att=r(bk,ky,va,key);idx=att.argmax(1);accept=similarity(r,ky,key,va)>=.999
     # Explicit schema validation guards learned routing, not a replacement for the learned key.
     tokens=words(prompt(n,rr,2));subjects=[NAMES.index(t) for t in tokens if t in NAMES];relations=[relwords.index(t) for t in tokens if t in relwords]
     allowed=len(subjects)==len(relations)==1 and tuple(key[0].tolist())==(subjects[0],relations[0]);count['guarded_reject']+=0 if allowed else 32
     if not allowed:accept=torch.zeros_like(accept)
     val=r.read(bk[torch.arange(32),idx]).argmax(1);good=(idx==j)&(val==vs[torch.arange(32),j])&ok&accept
     correct=good|(~ok&~accept)
     count['n']+=32;count['key_correct']+=int((key==gold).all(1).sum());count['present']+=int(ok.sum());count['absent']+=int((~ok).sum());count['correct_retrieval']+=int(good.sum());count['correct_abstention']+=int((~ok&~accept).sum());count['false_accept']+=int((~ok&accept).sum())
     if (n+rr)%4==0:count['held_n']+=32;count['held_correct']+=int(correct.sum())
     # Frozen Genesis generates only supported current-location answers. Other relation queries return structured results.
     if rr==0:
      for i in range(32):
       if not accept[i]:continue
       count['generated_n']+=1;place=PLACES[int(val[i])];subject=NAMES[n]
       other=NAMES[(n+1)%8];distractor=PLACES[(int(val[i])+1)%3]
       generated=generate(f'{subject} is at the {place}. {other} is at the {distractor}. where is {subject} now?')
       exact=' '.join(words(f'{subject} is now at the {PLACES[int(vs[i,j[i]])]}.'))
       count['generated_exact']+=int(bool(ok[i]) and generated==exact);count['unsupported_generated']+=int(not bool(ok[i]))
  results[name]=count
 # Check guard rejects ambiguous and unknown subjects without memory inference.
 bad=['what is the current place of unknown?','where is alder and birch now?','what is the current home place of alder?','hello']
 rejected=sum(not (sum(t in NAMES for t in words(s))==1 and sum(t in relwords for t in words(s))==1) for s in bad)
 report=dict(seed=seed,results=results,invalid_rejected=rejected,invalid_n=len(bad),scope='learned query router with function-word dropout and unknown-token masking; explicit subject-relation schema validation, held subject-relation pairs and held wording; frozen Eden hard reads; frozen Genesis current-location generation from explicit synthetic context; no private data or open-domain claims')
 print(json.dumps(report),flush=True);reports.append(report);torch.save(q.state_dict(),pathlib.Path(out)/f'query-{seed}.pt')
 for p,h in pins:assert hashlib.sha256(p.read_bytes()).hexdigest()==h
pathlib.Path(out,'report.json').write_text(json.dumps(reports,indent=2))
