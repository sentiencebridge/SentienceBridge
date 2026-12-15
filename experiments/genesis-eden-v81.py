"""V137: independent exact-key address control; frozen V134 calibration protocol."""
import torch,sys,pathlib,hashlib,json,copy,random
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
root,edenroot,out,checkpoint_root,reader_root,genesisroot=sys.argv[1:]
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
   exactidx=j;exactval=r.read(bk[torch.arange(len(j)),exactidx]).argmax(1)
   rows.append(torch.stack([similarity(r,ky,qq,va),ok.float(),(idx==j).float(),(z.argmax(1)==vs[torch.arange(len(idx)),j]).float(),(hard==vs[torch.arange(len(idx)),j]).float(),(exactval==vs[torch.arange(len(idx)),j]).float()],1))
 return torch.cat(rows)

# Frozen actual Genesis G45 representations and Eden V130/V133 latent values.
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES
out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
places=['grove','river','tower']
for seed,gs,trial in [(s,g,t) for s,g in [(11503,14701),(11504,14702)] for t in (0,1,2)]:
 torch.manual_seed(gs+6300)
 p=next(pathlib.Path(checkpoint_root).rglob(f'eden-v130-{seed}-shared_cell-3.pt'))
 rp=next(pathlib.Path(reader_root).rglob(f'eden-v133-reader-{seed}.pt'))
 gp=next(pathlib.Path(genesisroot).rglob(f'contrastive_replay-{gs}.pt'))
 pins={str(k):hashlib.sha256(k.read_bytes()).hexdigest() for k in (p,rp,gp)}
 m=Consolidator(3);m.load_state_dict(torch.load(p,weights_only=True));m.eval()
 r=Reader();r.load_state_dict(torch.load(rp,weights_only=True));r.eval()
 ck=torch.load(gp,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)}
 lm=LM(len(v),ck['dim'],ck['context']);lm.load_state_dict(ck['state']);lm.eval()
 for net in (m,r,lm):net.requires_grad_(False)
 @torch.no_grad()
 def fixture(k,n,held):
  bank,keys,valid,values=history(m.cell,k,n,64,.65,32)
  rows=[];mem=[];y=[]
  rr=random.Random(k)
  for i in range(n):
   ids=[j for j in range(32) if valid[i,j] and int(keys[i,j,0])<8 and ((int(keys[i,j,0])>=6)==held)]
   if not ids:continue
   j=rr.choice(ids);subject,relation=keys[i,j].tolist();idx,ok=target(keys[i:i+1],valid[i:i+1],keys[i,j][None]);assert bool(ok[0]);j=int(idx[0]);value=int(values[i,j]);name=NAMES[subject]
   # Explicit structured key lookup is supplied; text statement describes retrieved value.
   q=(f'{name} is at the {places[value]}.' if rr.randrange(2)==0 else f'now at the {places[value]} is {name}.') if not held else f'{name} is now at the {places[value]}.'
   rows.append([2]+[ix[w] for w in words(q)]+[3]);mem.append(bank[i,j]);y.append(value)
  width=max(map(len,rows));x=torch.tensor([a+[0]*(width-len(a)) for a in rows]);h=lm.emb(x)+lm.pos(torch.arange(width));h=lm.norm(lm.blocks(h,mask=lm.mask[:width,:width]));last=h[torch.arange(len(x)),x.ne(0).sum(1)-1];mask=x.ne(0).unsqueeze(-1);pooled=(h*mask).sum(1)/mask.sum(1)
  return h, x.ne(0),torch.stack(mem),torch.tensor(y)
 a,am,b,y=fixture(gs+81001,768,False);ta,tam,tb,ty=fixture(gs+81002,384,True)
 ca,cam,cb,cy=fixture(gs+81003,256,True)
 assert len(a)>300 and len(ta)>100 and len(ca)>100
 results={}
 for mode in ('gated_cycle','balanced_cycle','strong_write'):
  torch.manual_seed(gs+62003+100*trial)
  write=nn.Sequential(nn.Linear(2*ck['dim'],48),nn.Tanh(),nn.Linear(48,16));read=nn.Sequential(nn.Linear(16,48),nn.Tanh(),nn.Linear(48,2*ck['dim']));head=nn.Linear(2*ck['dim'],3)
  att=nn.Linear(ck['dim'],1);gate=nn.Parameter(torch.tensor(-1.0986123));opt=torch.optim.AdamW(list(write.parameters())+list(read.parameters())+list(head.parameters())+list(att.parameters())+[gate],lr=.003)
  gen=torch.Generator().manual_seed(gs+62004+100*trial)
  def features(x,mask):
   last=x[torch.arange(len(x)),mask.sum(1)-1];logits=att(x).squeeze(-1);logits=logits+(F.normalize(x,dim=-1)*F.normalize(last,dim=-1)[:,None]).sum(-1) if mode=='query_cycle' else logits;weights=logits.masked_fill(~mask,-1e4).softmax(-1);pooled=(x*weights[:,:,None]).sum(1);return torch.cat((last,(1-gate.sigmoid())*last+gate.sigmoid()*pooled if mode in ('gated_cycle','query_cycle','balanced_cycle','strong_write') else .75*last+.25*pooled),1)
  def cka(a,b):
   a=a-a.mean(0);b=b-b.mean(0);return (a.T@b).square().sum()/((a.T@a).square().sum()*(b.T@b).square().sum()).clamp_min(1e-12).sqrt()
  for step in range(250):
   ids=torch.randint(len(a),(32,),generator=gen)
   u=write(features(a[ids],am[ids]));z=read(b[ids])
   loss=(2. if mode=='strong_write' else 1.5 if mode=='balanced_cycle' else 1.)*F.cross_entropy(r.read(u),y[ids])+F.cross_entropy(head(z),y[ids])
   loss=loss+.05*F.mse_loss(u,b[ids])
   if mode in ('gated_cycle','query_cycle','balanced_cycle','strong_write'):
    loss=loss+.10*F.cross_entropy(head(read(u)),y[ids])+.10*F.cross_entropy(r.read(write(z)),y[ids])+.03*F.mse_loss(z,features(a[ids],am[ids]).detach())
   if mode in ('gated_cycle','query_cycle','balanced_cycle','strong_write'):
    sim=F.normalize(u,dim=1)@F.normalize(b[ids],dim=1).T/.15;positive=y[ids,None]==y[ids][None,:];loss=loss+.3*(torch.logsumexp(sim,1)-torch.logsumexp(sim.masked_fill(~positive,-1e4),1)).mean()
   opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   u=write(features(ta,tam));z=read(tb);p1=r.read(u).softmax(-1);p2=head(z).softmax(-1);target_y=F.one_hot(ty,3)
   cp=r.read(write(features(ca,cam)));cr=head(read(cb));truth=F.one_hot(cy,3);temps=(.75,1.,1.25,1.5,2.,3.)
   tw=min(temps,key=lambda t:float(((cp/t).softmax(-1)-truth).square().sum(1).mean()));tr=min(temps,key=lambda t:float(((cr/t).softmax(-1)-truth).square().sum(1).mean()))
   wprob=(r.read(u)/tw).softmax(-1);rprob=(head(z)/tr).softmax(-1)
   results[mode]=dict(calibrated_write_brier=float((wprob-target_y).square().sum(1).mean()),calibrated_read_brier=float((rprob-target_y).square().sum(1).mean()),write_temperature=tw,read_temperature=tr,n=len(ty),language_to_eden=int((p1.argmax(1)==ty).sum()),eden_to_language=int((p2.argmax(1)==ty).sum()),write_brier=float((p1-target_y).square().sum(1).mean()),read_brier=float((p2-target_y).square().sum(1).mean()),write_latent_mse=float(F.mse_loss(u,tb)),read_latent_mse=float(F.mse_loss(z,features(ta,tam))),write_cka=float(cka(u,tb)),read_cka=float(cka(z,features(ta,tam))),pool_weight=float(gate.sigmoid()) if mode in ('gated_cycle','query_cycle','balanced_cycle','strong_write') else .25)
  torch.save(dict(write=write.state_dict(),read=read.state_dict(),head=head.state_dict(),attention=att.state_dict(),pool_weight=float(gate.detach().sigmoid()) if mode in ('gated_cycle','query_cycle','balanced_cycle','strong_write') else .25,pins=pins),out/f'bridge-{gs}-{trial}-{mode}.pt')
 assert all(hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()==v for k,v in pins.items())
 print(json.dumps(dict(protocol='genesis-eden-v81-write-dose',seed=gs,trial=trial,results=results,pins=pins,scope='actual frozen G45 and Eden V130/V133; matched frozen predictions before and after independent temperature scaling; fresh independent calibration and evaluation histories, matched write-weighted versus control; identical budget; three adapter initializations per frozen parent, fresh histories, both with weak write alignment; two training word orders, held subject and novel wording; explicit structured keys, three place labels; not free-form conversation or joint end-to-end memory writes',promotion=False)),flush=True)