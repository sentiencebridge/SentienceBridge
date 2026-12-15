"""V151: fixed noise versus additional clean/noisy embedding consistency on fresh histories."""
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
reports=[]
for seed in (11503,11504):
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'));hsh=hashlib.sha256(p.read_bytes()).hexdigest();m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{seed}.pt'));rpin=hashlib.sha256(rp.read_bytes()).hexdigest();r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 cal=query_batch(r,*history(m.cell,13400,128,128,.35));thresholds=torch.linspace(.5,1.,501)
 # choose max balanced accuracy; tie favors rejecting absent queries.
 scores=[float(((cal[:,0]>=t)&(cal[:,1]>0)).sum()/cal[:,1].sum()+((cal[:,0]<t)&(cal[:,1]==0)).sum()/(cal[:,1]==0).sum()) for t in thresholds]
 th=float(thresholds[max(range(len(scores)),key=lambda i:(scores[i],i))])
 # Calibrate recency only using separate histories; preserve frozen embeddings and decoder.
 calbank=history(m.cell,14100,128,768,.55,128)
 r.log_age=True;r.recency=.08
 candidates=(1.,4.,16.,64.,256.)
 losses=[]
 for rate in candidates:
  r.temperature=rate;z=query_batch(r,*calbank);p0=z[:,1]>0
  losses.append(int((p0&(z[:,3]>0)).sum()))
 chosen=candidates[max(range(len(losses)),key=lambda i:(losses[i],-candidates[i]))]
 # Learn from two surface aliases per concept on 36/48 combinations.
 torch.manual_seed(seed+14300)
 r.requires_grad_(False)
 aliases=nn.Sequential(nn.Linear(32,48),nn.Tanh(),nn.Linear(48,32))
 class Factorized(nn.Module):
  def __init__(self):
   super().__init__();self.s=nn.Linear(24,16,bias=False);self.r=nn.Linear(8,16,bias=False)
  def forward(self,x):return torch.cat((self.s(x[:,:24]),self.r(x[:,24:])),1)
 aliases=Factorized()
 def tokens(q,k,other=None):
  other=k if other is None else other
  return torch.cat([F.one_hot(q[:,0]+12*k,24),F.one_hot(q[:,1]+4*other,8)],1).float()
 keys0=torch.cartesian_prod(torch.arange(12),torch.arange(4))
 heldmask=keys0.sum(1)%4==1
 gold=F.normalize(torch.cat([r.subject(keys0[:,0]),r.relation(keys0[:,1])],1),dim=1)
 import copy
 initial=copy.deepcopy(aliases.state_dict())
 for mode in ('fixed_noise','invariant_noise'):
  aliases.load_state_dict(initial)
  opt=torch.optim.AdamW(aliases.parameters(),lr=.006)
  ngtrain=torch.Generator().manual_seed(seed+149005)
  for t in range(240):
   raw=tokens(keys0,t%2)
   sd=.12
   raw=raw+sd*torch.randn(raw.shape,generator=ngtrain)
   logits=F.normalize(aliases(raw),dim=1)@gold.T*14
   loss=F.cross_entropy(logits[~heldmask][:,~heldmask],torch.arange(36))
   if mode=='invariant_noise':
    clean=F.normalize(aliases(tokens(keys0,t%2)),dim=1)
    noisy=F.normalize(aliases(raw),dim=1)
    loss=loss+.2*(1-(clean[~heldmask]*noisy[~heldmask]).sum(1)).mean()
   opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   bank,key,valid,val=history(m.cell,151080+seed,128,256,.5,32)
   emb=F.normalize(torch.cat([r.subject(key[:,:,0]),r.relation(key[:,:,1])],2),dim=2)
   # Calibration uses trained key combinations and independent histories, never held keys.
   cb,ckey,cv,cy=history(m.cell,151001+seed,128,128,.45,32)
   ce=F.normalize(torch.cat([r.subject(ckey[:,:,0]),r.relation(ckey[:,:,1])],2),dim=2)
   cs=[];cl=[]
   for k in (0,1):
    cq=F.normalize(aliases(tokens(keys0[~heldmask],k)),dim=1)
    for q,v0 in zip(keys0[~heldmask],cq):
     _,ok=target(ckey,cv,q.expand(len(ckey),2))
     cs.append((ce@v0).masked_fill(~cv,-1).max(1).values);cl.append(ok)
   cs=torch.cat(cs);cl=torch.cat(cl)
   thresholds=torch.linspace(-.2,1.,601)
   eligible=[float(t) for t in thresholds if not bool(((cs>=t)&~cl).any())]
   alias_threshold=min(eligible) if eligible else 1.01
   # Separate trained-key calibration, with prespecified noise levels and mixed surfaces.
   nc=[];nl=[];ng=torch.Generator().manual_seed(seed+151004)
   for sd in (0.,.05,.10,.15):
    for k in (0,1):
     for rep in range(4):
      raw=tokens(keys0[~heldmask],k,1-k)
      cq=F.normalize(aliases(raw+sd*torch.randn(raw.shape,generator=ng)),dim=1)
      for q,v0 in zip(keys0[~heldmask],cq):
       _,ok=target(ckey,cv,q.expand(len(ckey),2))
       nc.append((ce@v0).masked_fill(~cv,-1).max(1).values);nl.append(ok)
   nc=torch.cat(nc);nl=torch.cat(nl)
   robust_eligible=[float(t) for t in thresholds if not bool(((nc>=t)&~nl).any())]
   robust_threshold=min(robust_eligible) if robust_eligible else 1.01
   totals=[0]*7;clean_totals=[0]*5;robust_totals=[0]*3
   noise=torch.Generator().manual_seed(seed+151003)
   for k in (0,1):
    raw=tokens(keys0[heldmask],k,1-k);clean_query=F.normalize(aliases(raw),dim=1)
    query=F.normalize(aliases(raw+.14*torch.randn(raw.shape,generator=noise)),dim=1)
    for q,v0,vc in zip(keys0[heldmask],query,clean_query):
     j,ok=target(key,valid,q.expand(len(key),2))
     cscore=(emb@vc).masked_fill(~valid,-1);cbest=cscore.max(1).values;ca=(cscore>=cbest[:,None]-1e-6).long().argmax(1);cd=r.read(bank[torch.arange(len(bank)),ca]).argmax(1)
     for l,bits in enumerate((ok,ok&(ca==j),ok&(cbest>=alias_threshold)&(cd==val[torch.arange(len(bank)),j]),~ok,~ok&(cbest>=alias_threshold))):clean_totals[l]+=int(bits.sum())
     score=(emb@v0).masked_fill(~valid,-1)
     best,idx=score.max(1)
     addr=(score>=best[:,None]-1e-6).long().argmax(1)
     accept=best>=alias_threshold
     decoded=r.read(bank[torch.arange(len(bank)),addr]).argmax(1)
     for l,bits in enumerate((ok&(best>=robust_threshold)&(addr==j)&(decoded==val[torch.arange(len(bank)),j]),~ok&(best>=robust_threshold),ok&(best>=robust_threshold))):robust_totals[l]+=int(bits.sum())
     for l,bits in enumerate((ok,ok&(addr==j),ok&accept&(decoded==val[torch.arange(len(bank)),j]),~ok,~ok&accept,ok&(best>=.85)&(decoded==val[torch.arange(len(bank)),j]),~ok&(best>=.85))):totals[l]+=int(bits.sum())
   print(json.dumps(dict(seed=seed,mode=mode,alias_present=totals[0],latest_address=totals[1],accepted_correct=totals[2],absent=totals[3],false_accept=totals[4],clean_present=clean_totals[0],clean_latest_address=clean_totals[1],clean_accepted_correct=clean_totals[2],clean_absent=clean_totals[3],clean_false_accept=clean_totals[4],robust_threshold=robust_threshold,robust_accepted_correct=robust_totals[0],robust_false_accept=robust_totals[1],robust_accepted_present=robust_totals[2],noise_std=.14,updates=240,alias_threshold=alias_threshold,fixed_accepted_correct=totals[5],fixed_false_accept=totals[6])),flush=True)
   torch.save(aliases.state_dict(),pathlib.Path(out,f'aliases-{seed}-{mode}.pt'))
 results={}
 for name,length,rate,cap in [('small',512,.65,8),('medium',1024,.25,16),('expanded',512,.65,64),('large',1024,.65,128),('very_large',1024,.65,256),('zero_writes',512,0.,64)]:
  bank=history(m.cell,14229+length+cap,128,length,rate,cap);r.log_age=True;r.recency=.08;r.temperature=1.;control=query_batch(r,*bank);r.temperature=chosen;x=query_batch(r,*bank);present=x[:,1]>0;accept=x[:,0]>=th
  results[name]=dict(present=int(present.sum()),absent=int((~present).sum()),accepted_present=int((accept&present).sum()),false_accept=int((accept&~present).sum()),soft_correct=int((present&(x[:,3]>0)).sum()),hard_correct=int((present&(x[:,4]>0)).sum()),address_correct=int((present&(x[:,2]>0)).sum()),control_soft_correct=int((present&(control[:,3]>0)).sum()),control_address_correct=int((present&(control[:,2]>0)).sum()),control_hard_correct=int((present&(control[:,4]>0)).sum()),exact_key_control_correct=int((present&(x[:,5]>0)).sum()),exact_key_control_false_accept=0)
 report=dict(seed=seed,threshold=th,recency=.08,temperature=chosen,calibration_address_counts=losses,results=results,scope='independent V149 matched clean vs noise-trained alias adapters; both independently noise-calibrated; fresh held key combinations; calibration on same-surface trained keys on trained keys and separate histories; V142 validation-selected softmax inverse temperature versus fixed 1, same log-age bias, explicit exact-key control, frozen control; separate synthetic alias adapter trained on disjoint key combinations')
 print(json.dumps(report),flush=True);reports.append(report);assert hsh==hashlib.sha256(p.read_bytes()).hexdigest() and rpin==hashlib.sha256(rp.read_bytes()).hexdigest()
assert pin==hashlib.sha256(ep.read_bytes()).hexdigest()
pathlib.Path(out,'report.json').write_text(json.dumps(reports,indent=2))