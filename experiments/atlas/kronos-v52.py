"""Variable-length text-guided experience comparisons. Labels from bounded Hestia replay."""
import sys,json,subprocess,torch,itertools,importlib,random
sys.path.insert(0,'prometheus-source/experiments/prometheus')
prometheus=importlib.import_module('runtime-v31')

sys.path.insert(0,'integration-source/research_tracking/integration');sys.path.insert(0,'phi-source/experiments/phi')
from phi_v26_native import endpoint
from phi_v1 import points as phi_points
EdenTransport=importlib.import_module('eden-native-adapter-v1').EdenTransport
from pathlib import Path
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
transport=EdenTransport('/tmp/eden','/tmp/v130','/tmp/v133')
data=json.loads(subprocess.check_output(['node',str(Path(__file__).with_name('kronos-hestia-v52.mjs')),sys.argv[1]],text=True,timeout=120))
ord=['first','second','third','fourth','fifth','sixth'];props=['color','shape','daylight']
def rows(split,augment=False):
 out=[]
 for i,r in enumerate(data[split]):
  names=' '.join(ord[j] for j in r['indices']);prop=props[r['property']]
  q=f'observations {names} compare {prop} across' if split=='held' else (f'compare observations {names} across {prop}' if augment and i%3==0 else f'compare {prop} across {names} observations' if i%2 else f'across {names} observations compare {prop}')
  out.append((q,r))
 return out
train=rows('train');vocab={w:i+2 for i,w in enumerate(sorted({w for q,r in train for w in q.split()}))}
def pack(rs):
 t=torch.tensor([[vocab.get(w,1) for w in q.split()]+[0]*(14-len(q.split())) for q,r in rs])
 x=torch.tensor([r['events'] for q,r in rs]);v=torch.cat([F.one_hot(x[:,:,0],2),F.one_hot(x[:,:,1],6),F.one_hot(x[:,:,2],3),F.one_hot(x[:,:,3],5)],-1).float()
 lens=torch.tensor([len(r['indices']) for q,r in rs]);idx=torch.tensor([r['indices']+[6]*(5-len(r['indices'])) for q,r in rs]);p=torch.tensor([r['property'] for q,r in rs]);y=torch.tensor([r['relations']+[-100]*(4-len(r['relations']))+[r['endpoint']] for q,r in rs]);return t,v,idx,p,y,lens
class Net(nn.Module):
 def __init__(self,pair,attend=False,count=False,aligned=False,mask_roles=False):
  super().__init__();self.pair=pair;self.attend=attend;self.count=count;self.aligned=aligned;self.mask_roles=mask_roles;self.count_token=nn.Linear(32,1);self.emb=nn.Embedding(len(vocab)+2,32,padding_idx=0);self.text=nn.GRU(32,48,batch_first=True);self.roles=nn.Linear(48,35);self.att=nn.Linear(48,5);self.role_token=nn.Linear(48,7);self.local=nn.Linear(32,48);self.prop=nn.Linear(48,3);self.length=nn.Linear(48,3);self.events=nn.Sequential(nn.Linear(16,32),nn.Tanh());self.rnn=nn.GRU(35,48,batch_first=True);self.out=nn.Linear(48,5);self.endpoint=nn.Linear(48,5);self.relate=nn.Sequential(nn.Linear(99,48),nn.Tanh(),nn.Linear(48,5))
 def forward(self,t,x):
  e=self.emb(t);z=self.text(e)[0];h=z[torch.arange(len(t)),t.ne(0).sum(1)-1];r=self.roles(h).reshape(-1,5,7);local=z+self.local(e);token_count=self.count_token(e).sigmoid().squeeze(-1).masked_fill(t.eq(0),0);rank=token_count.cumsum(1);att_logits=self.att(local);att_logits=att_logits-3*(rank[:,:,None]-torch.arange(1,6)[None,None,:]).square()+torch.log(token_count[:,:,None].clamp_min(1e-6)) if self.aligned else att_logits;att=att_logits.masked_fill(t.eq(0)[:,:,None],-1e9).softmax(1);rt=self.role_token(att.transpose(1,2)@local);r=r+rt if self.attend else r;pooled=(local*t.ne(0)[:,:,None]).sum(1)/t.ne(0).sum(1)[:,None];h=pooled if self.attend else h;p=self.prop(h);l=self.length(h);count=self.count_token(e).sigmoid().squeeze(-1).masked_fill(t.eq(0),0).sum(1);l=-(count[:,None]-torch.arange(3,6)[None]).square()*4 if self.count else l
  if self.mask_roles:
   active=torch.arange(5)[None,:]<(l.argmax(-1)+3)[:,None];r=r.masked_fill((~active)[:,:,None] & (torch.arange(7)[None,None,:]!=6),-1e4)
  a=r.softmax(-1)[:,:,:6];b=p.softmax(-1);u=a@self.events(x);z=self.rnn(torch.cat((u,b[:,None].expand(-1,5,-1)),-1))[0];last=l.argmax(-1)+2
  if self.pair:
   def rel(a,c):return self.relate(torch.cat((a,c,c-a,b),1))
   y=torch.stack([rel(u[:,i],u[:,i+1]) for i in range(4)]+[rel(u[:,0],u[torch.arange(len(t)),last])],1)
  else:y=torch.cat((self.out(z[:,1:]),self.endpoint(z[torch.arange(len(t)),last])[:,None]),1)
  return r,p,l,y
out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);t,x,ix,p,y,l=pack(train)
for seed in (25441,25442,25443):
 for arm in ('endpoint_emphasis',):
  torch.manual_seed(seed);m=Net(True,True,True,True,arm=='masked_roles');t,x,ix,p,y,l=pack(rows('train',True));opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed+1)
  for step in range(500):
   ids=torch.randint(len(t),(48,),generator=g);a,b,c,d=m(t[ids],x[ids]);rel_loss=F.cross_entropy(d.reshape(-1,5),y[ids].flatten(),reduction='none').reshape(-1,5);rel_loss=(rel_loss.sum(1)/y[ids].ne(-100).sum(1)).mean() if arm=='length_balanced' else F.cross_entropy(d.reshape(-1,5),y[ids].flatten());loss=rel_loss+(F.cross_entropy(a.reshape(-1,7),ix[ids].flatten()) if arm=='aligned_control' else F.cross_entropy(a[ix[ids]!=6],ix[ids][ix[ids]!=6]) +(.375 if arm=='moderate_role_loss' else .5 if arm=='balanced_role_loss' else .25+.75*step/499)*F.cross_entropy(a[ix[ids]==6],ix[ids][ix[ids]==6]) if (ix[ids]==6).any() else F.cross_entropy(a.reshape(-1,7),ix[ids].flatten()))+F.cross_entropy(b,p[ids])+F.cross_entropy(c,l[ids]-3)+((.25+.5*step/499)*F.cross_entropy(d[:,-1],y[ids,-1]) if arm=='scheduled_endpoint' else 0.5*F.cross_entropy(d[:,-1],y[ids,-1]) if arm=='scheduled_role_endpoint' else (.5 if arm in ('endpoint_emphasis','length_balanced') else .35 if arm=='moderate_role_loss' else .25)*F.cross_entropy(d[:,-1],y[ids,-1]) if arm in ('half_endpoint','endpoint_emphasis','moderate_role_loss','balanced_role_loss','length_balanced') else 0.);opt.zero_grad();loss.backward();opt.step()
  m.eval()
  with torch.no_grad():
   for split in ('confirm','held'):
    a,b,c,d,e,f=pack(rows(split));r,pr,ll,z=m(a,b);ok=(z.argmax(-1)==e)|(e==-100);exact=ok.all(1)&(ll.argmax(-1)==f-3)
    raw=rows(split)
    values=torch.tensor([case['events'] for _,case in raw]);original=values.flatten(1)
    for noise in (0.,.1,.25):
     decoded,_=transport.transport(original,noise,seed)
     ev=decoded.reshape(-1,6,4);limits=torch.tensor([1,5,2,4]);valid=(ev<=limits).all((1,2))
     # Invalid decoded values are not silently accepted; score as uniform abstention.
     safe=torch.minimum(ev,limits)
     features=torch.cat([F.one_hot(safe[:,:,0],2),F.one_hot(safe[:,:,1],6),F.one_hot(safe[:,:,2],3),F.one_hot(safe[:,:,3],5)],-1).float()
     mr,mp,ml,mz=m(a,features);pred=mz[:,-1].softmax(-1);pred=torch.where(valid[:,None],pred,torch.full_like(pred,.2))
     truth=F.one_hot(e[:,-1],5);basep=z[:,-1].softmax(-1)
     print(json.dumps(dict(protocol='kronos-v52-eden-native-transport',seed=seed,split=split,noise=noise,n=len(e),exact_history=int((decoded==original).all(1).sum()),valid=int(valid.sum()),base_brier=float((basep-truth).square().sum(1).mean()),memory_brier=float((pred-truth).square().sum(1).mean()),base_exact=int((basep.argmax(-1)==e[:,-1]).sum()),memory_exact=int((valid&(pred.argmax(-1)==e[:,-1])).sum()),scope='frozen Eden value transport before native neural reasoning; explicit ordered slots; no target labels at retrieval')),flush=True)
    base=z[:,-1].softmax(-1);fused=base.clone();used=0;sampling={k:base.clone() for k in ('golden','random','exact')};available=0;native=base.clone();matched=base.clone();votes={}
    for i,(_,case) in enumerate(raw):
     length=int(ll[i].argmax())+3;prop=int(pr[i].argmax());events=case['events'];domain=int(prop==2);role_log=r[i].log_softmax(-1)
     # Predict the next value from a learned prefix, without the last value.
     # The original host still gets its usual full context. This tests added value only.
     roles=role_log[:length].argmax(1).tolist()
     if roles==sorted(set(roles)) and max(roles)<6 and all(events[j][0]==domain for j in roles):
      guess=endpoint([events[j][prop+1] for j in roles[:-1]],prop)
      if guess is not None:
       votes[i]=guess
       native[i]=.85*base[i]+.15*F.one_hot(torch.tensor(guess),5)
       matched[i]=.85*base[i]+.15*F.one_hot(base[i].argmax(),5)
     def compare(j,k):
      a,b=events[j][prop+1],events[k][prop+1]
      return (0 if b<a else 2 if b>a else 1) if prop==2 else (3 if a==b else 4)
     candidates=[]
     for inds in itertools.combinations(range(6),length):
      if not all(events[j][0]==domain for j in inds):continue
      score=sum(float(role_log[k,j]) for k,j in enumerate(inds));table=[compare(j,k) for j,k in zip(inds,inds[1:])]+[compare(inds[0],inds[-1])];candidates.append((score,table))
     if candidates:
      available+=1
      scores=torch.tensor([s for s,v in candidates]).softmax(0);cumulative=scores.cumsum(0);endpoints=torch.tensor([v[-1] for s,v in candidates])
      exact_dist=torch.zeros(5).scatter_add_(0,endpoints,scores)
      sampling['exact'][i]=.85*base[i]+.15*exact_dist
      for method in ('golden','random'):
       u=torch.tensor(phi_points(method,32,random.Random(seed*10000+i)))
       idx=torch.searchsorted(cumulative,u).clamp(max=len(scores)-1);dist=torch.bincount(endpoints[idx],minlength=5).float()/32
       sampling[method][i]=.85*base[i]+.15*dist
     tables=[v for s,v in sorted(candidates,reverse=True)[:8]];obs={j:int(z[i,j].argmax()) for j in range(length-1)}
     if tables:
      ans=prometheus.consensus(tables,obs,length-1,max_errors=1);v=ans['value']
      if v is not None and ans['confidence']>=.99 and v==int(base[i].argmax()):
       fused[i]=.85*base[i]+.15*F.one_hot(torch.tensor(v),5);used+=1
    print(json.dumps(dict(protocol='kronos-v52-recurrence',seed=seed,split=split,n=len(e),used=len(votes),wrong=sum(int(e[i,-1])!=v for i,v in votes.items()),results={name:dict(brier=float((prob-F.one_hot(e[:,-1],5)).square().sum(1).mean()),exact=int((prob.argmax(1)==e[:,-1]).sum())) for name,prob in [('base',base),('native',native),('matched',matched)]})),flush=True)
    print(json.dumps(dict(protocol='kronos-v52-phi-native-sampling',seed=seed,split=split,n=len(e),available=available,base_brier=float((base-F.one_hot(e[:,-1],5)).square().sum(1).mean()),results={k:dict(brier=float((p-F.one_hot(e[:,-1],5)).square().sum(1).mean()),exact=int((p.argmax(1)==e[:,-1]).sum())) for k,p in sampling.items()},scope='actual PHI V1 golden sampler on native candidate event sequence posterior; exact marginal and random controls; 32 draws; no recurrence discovery')),flush=True)
    print(json.dumps(dict(protocol='kronos-v52-prometheus-ablation',seed=seed,split=split,n=len(e),used=used,base_brier=float((base-F.one_hot(e[:,-1],5)).square().sum(1).mean()),fused_brier=float((fused-F.one_hot(e[:,-1],5)).square().sum(1).mean()),base_exact=int((base.argmax(-1)==e[:,-1]).sum()),fused_exact=int((fused.argmax(-1)==e[:,-1]).sum()),authority=False,scope='frozen matched neural output; actual Prometheus consensus over bounded candidate event sequences constructed from model-inferred roles and property; target endpoint labels used only for scoring')),flush=True)
    print(json.dumps(dict(protocol='kronos-v52',seed=seed,arm=arm,split=split,n=len(e),endpoint_brier=float((z[:,-1].softmax(-1)-F.one_hot(e[:,-1],5)).square().sum(1).mean()),sequence_exact=int(exact.sum()),length_exact=int((ll.argmax(-1)==f-3).sum()),role_exact=int((r.argmax(-1)==c).all(1).sum()),endpoint_exact=int(ok[:,-1].sum()),by_length={str(k):dict(n=int((f==k).sum()),exact=int((exact&(f==k)).sum())) for k in (3,4,5)},updates=500,length_balanced=arm=='length_balanced',augmentation=True,token_attention=True,learned_count=True,rank_aligned=True,masked_roles=arm=='masked_roles',authority=False,ingestion=False)),flush=True)
  transport.verify()
  torch.save(dict(state=m.state_dict(),vocab=vocab),out/f'variable-{seed}-{arm}.pt')