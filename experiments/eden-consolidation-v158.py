"""Content addressing in full and sparse banks. Matched training budget."""
import torch,sys,pathlib,hashlib,json,copy
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root,reader_root=sys.argv[1:]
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
  age=torch.arange(bank.shape[1]).float()[None];penalty=torch.log1p(age) if getattr(self,'log_age',False) else age;score=(k*query[:,None]).sum(-1)*self.scale.exp().clamp(max=100)-penalty*getattr(self,'recency',.12)
  a=(score*getattr(self,'temperature',1.)).masked_fill(~valid,-1e4).softmax(-1);return self.read((a[:,:,None]*bank).sum(1)),a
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
   exactidx=j;exactval=r.read(bk[torch.arange(len(j)),exactidx]).argmax(1)
   rows.append(torch.stack([similarity(r,ky,qq,va),ok.float(),(idx==j).float(),(z.argmax(1)==vs[torch.arange(len(idx)),j]).float(),(hard==vs[torch.arange(len(idx)),j]).float(),(exactval==vs[torch.arange(len(idx)),j]).float()],1))
 return torch.cat(rows)

# Complementary memory pilot. Episodic recall and semantic prediction are
# distinct tasks; an absent episodic key never licenses a semantic answer.
out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
keys=torch.cartesian_prod(torch.arange(12),torch.arange(4))
held=(keys.sum(1)%4==1)
class Semantic(nn.Module):
 def __init__(self,factor):
  super().__init__();self.factor=factor;self.scale=nn.Parameter(torch.zeros(3));self.cross=nn.Parameter(torch.zeros(3,3));self.interaction=nn.Sequential(nn.Linear(6,12),nn.Tanh(),nn.Linear(12,3));nn.init.zeros_(self.interaction[-1].weight);nn.init.zeros_(self.interaction[-1].bias);self.subject=nn.Embedding(12,3);self.relation=nn.Embedding(4,3);self.table=nn.Embedding(48,3)
  nn.init.zeros_(self.subject.weight);nn.init.zeros_(self.relation.weight);nn.init.zeros_(self.table.weight)
 def forward(self,k):
  a=self.subject(k[:,0]);b=self.relation(k[:,1]);return a+b+(a@self.cross)*b if self.factor=='cross' else a+b+self.scale*a*b if self.factor=='bilinear' else a+b+self.interaction(torch.cat((a,b),1)) if self.factor=='nonlinear' else a+b if self.factor=='factorized' else self.table(k[:,0]*4+k[:,1])
for seed in (11503,11504,11505):
 parent_seed=11504 if seed==11505 else seed
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{parent_seed}-shared_cell-3.pt'));rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{parent_seed}.pt'))
 pins={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in (p,rp)}
 m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval();r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 g=torch.Generator().manual_seed(seed+158000)
 # Recurring statistical regularities, distinct from individual episodic events.
 s=torch.randn(12,3,generator=g)*1.5;rel=torch.randn(4,3,generator=g)*1.5
 a=s[keys[:,0]];b=rel[keys[:,1]];probs=(a+b+.3*a*b+.4*a.roll(1,1)*b).softmax(1)
 train_ids=torch.where(~held)[0];indices=train_ids[torch.randint(len(train_ids),(4096,),generator=g)]
 labels=torch.multinomial(probs[indices],1,generator=g).flatten()
 test_ids=torch.where(held)[0].repeat_interleave(128)
 targets=torch.multinomial(probs[test_ids],1,generator=g).flatten()
 one=F.one_hot(targets,3).float()
 results={}
 for mode in ('factorized','bilinear','cross'):
  torch.manual_seed(seed+158001);net=Semantic(mode);opt=torch.optim.AdamW(net.parameters(),lr=.03)
  gen=torch.Generator().manual_seed(seed+158001)
  for step in range(240):
   batch=torch.randint(len(indices),(64,),generator=gen);loss=F.cross_entropy(net(keys[indices[batch]]),labels[batch]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   pred=net(keys[test_ids]).softmax(-1)
   results[mode]=dict(n=len(targets),correct=int((pred.argmax(1)==targets).sum()),brier=float((pred-one).square().sum(1).mean()),distribution_mse=float((pred-probs[test_ids]).square().mean()))
  torch.save(net.state_dict(),out/f'semantic-{seed}-{mode}.pt')
 # Train a bounded content-addressing adapter without supplying exact-match indices at inference.
 # The latest matching slot is supervised only on synthetic training histories.
 trainbank,tk,tv,tvals=history(m.cell,seed+158002,192,128,.45,32)
 calbank,ckeys,cv,cvals=history(m.cell,seed+158003,96,192,.5,32)
 bank,k,v,vals=history(m.cell,seed+158004,128,256,.5,32)
 sparse=history(m.cell,seed+158007,128,48,.10,32)
 # Thin training examples without changing order. The newest write is slot 0.
 class Address(nn.Module):
  def __init__(self,learned,split=False):
   super().__init__();self.learned=learned;self.split=split;self.presence=nn.Sequential(nn.Linear(3,16),nn.Tanh(),nn.Linear(16,1));self.s=nn.Embedding(12,16);self.r=nn.Embedding(4,16);self.age=nn.Parameter(torch.tensor(.12));self.scale=nn.Parameter(torch.tensor(2.));self.null=nn.Parameter(torch.tensor(0.))
  def forward(self,keys,valid,q):
   if self.learned:
    z=F.normalize(torch.cat((self.s(keys[:,:,0]),self.r(keys[:,:,1])),dim=-1),dim=-1)
    qq=F.normalize(torch.cat((self.s(q[:,0]),self.r(q[:,1])),dim=-1),dim=-1)
    score=(z*qq[:,None]).sum(-1)*self.scale.exp().clamp(max=80)-self.age.abs()*torch.arange(keys.shape[1])
   else:
    score=(keys==q[:,None]).float().sum(-1)*8-.12*torch.arange(keys.shape[1])
   score=score.masked_fill(~valid,-1e4)
   if self.split:
    evidence=score
    if arm=='content_only_null':
     # Estimate absence before applying the age penalty. Handle single-slot banks.
     evidence=(z*qq[:,None]).sum(-1)*self.scale.exp().clamp(max=80)
     evidence=evidence.masked_fill(~valid,-1e4)
    top=evidence.topk(2,dim=1).values
    runner=top[:,1] if arm!='content_only_null' else torch.where(valid.sum(1)>1,top[:,1],top[:,0])
    f=torch.stack((top[:,0],top[:,0]-runner,torch.logsumexp(evidence,1)),1).clamp(-100,100)
    null=self.presence(f)
   else:null=self.null.expand(len(q),1)
   return torch.cat((score,null),1)
 for arm in ('learned_null','mixed_capacity','content_only_null'):
  torch.manual_seed(seed+158005);net=Address(True,True);opt=torch.optim.AdamW(net.parameters(),lr=.012);rng=torch.Generator().manual_seed(seed+158006)
  caps=torch.Generator().manual_seed(seed+158008)
  for step in range(320):
   ids=torch.randint(len(tk),(64,),generator=rng);q=keys[torch.randint(len(keys),(64,),generator=rng)]
   visible=tv[ids]
   if arm!='learned_null':
    capacity=torch.randint(1,33,(64,1),generator=caps)
    visible=visible & ((torch.arange(32)<capacity) | (torch.arange(64)[:,None]>=32))
   j,ok=target(tk[ids],visible,q);y=torch.where(ok,j,torch.full_like(j,32))
   logits=net(tk[ids],visible,q);loss=F.cross_entropy(logits,y);opt.zero_grad();loss.backward();opt.step()
  @torch.no_grad()
  def collect(b,k,v,vals):
   rec=[]
   for key in keys:
    q=key.expand(len(k),2);j,ok=target(k,v,q);p=net(k,v,q).softmax(1);idx=p[:,:32].argmax(1);value=r.read(b[torch.arange(len(b)),idx]).argmax(1)
    rec.append(torch.stack((ok.float(),(idx==j).float(),(value==vals[torch.arange(len(b)),j]).float(),p[:,:32].max(1).values,p[:,32]),1))
   return torch.cat(rec)
  cal=collect(calbank,ckeys,cv,cvals);heldrows=collect(bank,k,v,vals)
  # Choose threshold only on independent calibration streams with absent examples.
  options=[]
  for th in tuple(x/100 for x in range(20,100,2)):
   accept=(cal[:,3]>=th)&(cal[:,3]>cal[:,4]);false=int((accept&(cal[:,0]==0)).sum());correct=int((accept&(cal[:,0]==1)&(cal[:,1]==1)&(cal[:,2]==1)).sum())
   wrong=int((accept&(cal[:,0]==1)&((cal[:,1]==0)|(cal[:,2]==0))).sum())
   if false==0 and wrong==0:options.append((correct,th))
  th=max(options)[1] if options else 1.1
  for label,heldrows in [('full',heldrows),('sparse',collect(*sparse))]:
   present=heldrows[:,0]==1;accept=(heldrows[:,3]>=th)&(heldrows[:,3]>heldrows[:,4])
   results[arm+"_"+label]=dict(n=len(heldrows),present=int(present.sum()),absent=int((~present).sum()),accepted=int(accept.sum()),correct=int((accept&present&(heldrows[:,1]==1)&(heldrows[:,2]==1)).sum()),false_accept=int((accept&~present).sum()),wrong_present=int((accept&present&((heldrows[:,1]==0)|(heldrows[:,2]==0))).sum()),threshold=th,absence_brier=float(((1-heldrows[:,4])-heldrows[:,0]).square().mean()))
  torch.save(net.state_dict(),out/f'address-{seed}-{arm}.pt')
 print(json.dumps(dict(protocol='eden-v158-occupancy-shift',seed=seed,parent_seed=parent_seed,results=results,pins=pins,scope='synthetic latent additive and multiplicative regularities; cross-feature bilinear residual versus additive and diagonal bilinear comparators, held subject-relation combinations; neural semantic classifier trained on prior noisy samples; learned content-addressing with matched learned null slots; full-bank calibrated threshold frozen on sparse banks and independent no-error calibration and no exact-key gate at inference; no semantic fallback for absent episodic requests; no Genesis')),flush=True)
 assert all(hashlib.sha256(pathlib.Path(q).read_bytes()).hexdigest()==v for q,v in pins.items())
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
