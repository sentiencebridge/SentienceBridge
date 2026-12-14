"""V26 balanced novel-token sampling, V23 losses and matched step budget."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
for seed in (11503,11504):
 torch.manual_seed(seed);rng=random.Random(seed)
 p=next(root.rglob(f'paraphrase-{seed}.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest();ck=torch.load(p,weights_only=True)
 old=ck['vocab'];new=[w for w in ('orchard','harbor','meadow','canyon','desert','marsh') if w not in old][:4];assert len(new)==4
 vocab=old+new;ix={w:i for i,w in enumerate(vocab)}
 base=LM(len(old),ck['dim'],ck['context']);base.load_state_dict(ck['state']);base.eval()
 m=LM(len(vocab),ck['dim'],ck['context']);st=m.state_dict()
 for k,v in ck['state'].items():
  if k in ('emb.weight','head.weight'):
   st[k][:len(old)]=v;st[k][len(old):]=torch.stack([v[old.index(x)] for x in ('grove','river','tower','forest')]) + torch.randn_like(st[k][len(old):])*.02
  else:st[k]=v.clone()
 m.load_state_dict(st);opt=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=0)
 def pair(n,v,form):return (form.format(n=n,p=v),f'{n} is now at the {v}.')
 forms=['{n} is at the {p}. where is {n} now?','{n} is at the {p}. tell me where {n} is.','{n} is at the {p}. where is {n}?','{n} is at the {p}. where is {n} at now?']
 train=[pair(n,v,f) for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3!=0 for f in forms]
 replay=[pair(n,v,f) for i,n in enumerate(NAMES) for j,v in enumerate(('grove','river','tower')) if (i+j)%3!=0 for f in forms if all(w in ix for w in words(' '.join(pair(n,v,f))))]
 # Replay temporal forms with training-only subject/location pairs.
 replay+= [(f'{n} was at the grove. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.') for i,n in enumerate(NAMES) for j,v in enumerate(('river','tower')) if (i+j)%3!=0]
 assert train and replay
 def encode(q,a):
  pre=[2]+[ix.get(w,1) for w in words(q)]+[3];ans=[ix.get(w,1) for w in words(a)]+[4];return pre,ans
 buckets={v:[p for p in train if v in words(p[1])] for v in new}
 assert all(buckets.values()) and sum(map(len,buckets.values()))==len(train)
 counts={v:0 for v in new}
 for step in range(640):
  schedule=[new[(step*10+j)%len(new)] for j in range(10)]
  for v in schedule:counts[v]+=1
  batch=[encode(*rng.choice(buckets[v])) for v in schedule]+[encode(*rng.choice(replay)) for _ in range(14)]
  size=max(len(p)+len(a)-1 for p,a in batch);xx=[];yy=[]
  for p0,a in batch:
   full=p0+a;xx.append(full[:-1]+[0]*(size-len(full)+1));yy.append([-100]*(len(p0)-1)+a+[-100]*(size-len(full)+1))
  x=torch.tensor(xx);y=torch.tensor(yy);z=m(x)
  ce=F.cross_entropy(z.reshape(-1,len(vocab)),y.flatten(),ignore_index=-100,reduction='none').reshape_as(y)
  weights=torch.ones_like(ce);weights[:10]=1.125
  # Concentrate extra learning signal on the novel semantic token, not the boilerplate.
  weights[:10]=torch.where(y[:10]>=len(old),torch.full_like(weights[:10],2.),weights[:10])
  loss=(ce*weights).sum()/(weights*(y!=-100)).sum()
  # Distill old-token logits on replay answers only; CE also penalizes new-token intrusion.
  with torch.no_grad():teacher=base(x[10:])
  mask=y[10:]!=-100
  distill_rows=F.kl_div(F.log_softmax(z[10:,:,:len(old)][mask]/2,dim=-1),F.softmax(teacher[mask]/2,dim=-1),reduction='none').sum(-1)*4
  # Full-softmax teacher alignment penalizes mass stolen by newly added vocabulary.
  old_logits=z[10:][mask]/2
  target=F.pad(F.softmax(teacher[mask]/2,dim=-1),(0,len(new)))
  # Trust teacher where its highest-probability token agrees with the known answer.
  # Ground truth remains the training target on weak teacher examples.
  confidence=teacher[mask].softmax(-1).max(-1).values.detach()
  agrees=(teacher[mask].argmax(-1)==y[10:][mask]).float()
  weight=.5+2*confidence*agrees
  full=F.kl_div(F.log_softmax(old_logits,dim=-1),target,reduction='none').sum(-1)
  gate=.25+.75*agrees
  loss=loss+.25*(gate*distill_rows).mean()+(gate*weight*full).mean()*4
  opt.zero_grad();loss.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()

 m.eval()
 @torch.no_grad()
 def probe(model,q,a,limit):
  pre,ans=encode(q,a);ids=[x if x<limit else 1 for x in pre];res=[]
  for _ in range(24):
   z=model(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());res.append(k)
   if k==4:break
   ids.append(k)
  return res==ans
 held=[pair(n,v,'{n} is at the {p}. tell me where {n} is now.') for i,n in enumerate(NAMES) for j,v in enumerate(new) if (i+j)%3==0]
 retain=[pair(n,v,'{n} is at the {p}. where is {n} now?') for i,n in enumerate(NAMES) for j,v in enumerate(('grove','river','tower')) if (i+j)%3==0]
 temporal=[(f'{n} was at the grove. update: {n} is at the {v}. where is {n} now?',f'{n} is now at the {v}.') for i,n in enumerate(NAMES) for j,v in enumerate(('river','tower')) if (i+j)%3==0]
 report=dict(temporal_n=len(temporal),temporal_before=sum(probe(base,q,a,len(old)) for q,a in temporal),temporal_after=sum(probe(m,q,a,len(vocab)) for q,a in temporal),initialization='V26 balanced novel-token draws; V23 loss; 640 matched steps; reused diagnostic split',novel_draw_counts=counts,train_correct=sum(probe(m,q,a,len(vocab)) for q,a in train),train_n=len(train),seed=seed,old_vocab=len(old),new_tokens=new,held_n=len(held),new_correct=sum(probe(m,q,a,len(vocab)) for q,a in held),baseline_new_correct=sum(probe(base,q,a,len(old)) for q,a in held),retention_n=len(retain),retention_before=sum(probe(base,q,a,len(old)) for q,a in retain),retention_after=sum(probe(m,q,a,len(vocab)) for q,a in retain))
 assert set(counts.values())=={1600}
 print(json.dumps(report),flush=True);assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
