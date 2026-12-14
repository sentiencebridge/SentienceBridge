"""V11: extend independently trained Genesis vocabulary; synthetic held pairs."""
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
 for step in range(640):
  batch=[encode(*rng.choice(train)) for _ in range(12)]+[encode(*rng.choice(replay)) for _ in range(12)]
  size=max(len(p)+len(a)-1 for p,a in batch);xx=[];yy=[]
  for p0,a in batch:
   full=p0+a;xx.append(full[:-1]+[0]*(size-len(full)+1));yy.append([-100]*(len(p0)-1)+a+[-100]*(size-len(full)+1))
  x=torch.tensor(xx);y=torch.tensor(yy);z=m(x)
  loss=F.cross_entropy(z.reshape(-1,len(vocab)),y.flatten(),ignore_index=-100)
  # Distill old-token logits on replay answers only; CE also penalizes new-token intrusion.
  with torch.no_grad():teacher=base(x[12:])
  mask=y[12:]!=-100
  distill=F.kl_div(F.log_softmax(z[12:,:,:len(old)][mask]/2,dim=-1),F.softmax(teacher[mask]/2,dim=-1),reduction='batchmean')*4
  # Full-softmax teacher alignment penalizes mass stolen by newly added vocabulary.
  old_logits=z[12:][mask]/2
  target=F.pad(F.softmax(teacher[mask]/2,dim=-1),(0,len(new)))
  # Trust teacher where its highest-probability token agrees with the known answer.
  # Ground truth remains the training target on weak teacher examples.
  confidence=teacher[mask].softmax(-1).max(-1).values.detach()
  agrees=(teacher[mask].argmax(-1)==y[12:][mask]).float()
  weight=.25+1.5*confidence*agrees
  full=F.kl_div(F.log_softmax(old_logits,dim=-1),target,reduction='none').sum(-1)
  loss=loss+.25*distill+(weight*full).mean()*4
  opt.zero_grad();loss.backward()
  # Scale actual optimizer displacement, not gradients normalized by Adam.
  before={name:param.detach().clone() for name,param in m.named_parameters()}
  torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  with torch.no_grad():
   scale=0 if step<160 else .25
   for name,param in m.named_parameters():
    old_p=before[name]
    if name in ('emb.weight','head.weight'):
     param[:len(old)].copy_(old_p[:len(old)]+scale*(param[:len(old)]-old_p[:len(old)]))
    else:param.copy_(old_p+scale*(param-old_p))
   if step<160:
    for name,param in m.named_parameters():
     if name in ('emb.weight','head.weight'):assert torch.equal(param[:len(old)],before[name][:len(old)])
     else:assert torch.equal(param,before[name])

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
 report=dict(temporal_n=len(temporal),temporal_before=sum(probe(base,q,a,len(old)) for q,a in temporal),temporal_after=sum(probe(m,q,a,len(vocab)) for q,a in temporal),initialization='explicit post-Adam displacement control',train_correct=sum(probe(m,q,a,len(vocab)) for q,a in train),train_n=len(train),seed=seed,old_vocab=len(old),new_tokens=new,held_n=len(held),new_correct=sum(probe(m,q,a,len(vocab)) for q,a in held),baseline_new_correct=sum(probe(base,q,a,len(old)) for q,a in held),retention_n=len(retain),retention_before=sum(probe(base,q,a,len(old)) for q,a in retain),retention_after=sum(probe(m,q,a,len(vocab)) for q,a in retain))
 print(json.dumps(report),flush=True);torch.save(dict(state=m.state_dict(),vocab=vocab,dim=ck['dim'],context=ck['context']),out/f'vocab-{seed}.pt');assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
