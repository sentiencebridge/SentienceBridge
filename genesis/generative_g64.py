"""Independent raw autoregressive two-update learning, matched retention and counterfactual learning. No Eden."""
import torch,random,json,hashlib,pathlib,sys
from torch.nn import functional as F
from generative_v147 import LM,words,NAMES,PLACES,corpus
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def examples(hold):
 rows=[]
 for i,n in enumerate(NAMES):
  for j,m in enumerate(NAMES):
   if i==j or ((i+j)%4==0)!=hold:continue
   for k,a in enumerate(PLACES):
    b,c,d=[PLACES[(k+t)%8] for t in ((3,6,1) if hold else (1+(j%3),3+(i%3),5+(k%3)))]
    for rev in (False,True):
     parts=[f'{n} is at the {a}.',f'{m} is at the {b}.']
     if rev:parts.reverse()
     update=[f'{n} is now at the {c}.',f'now at the {d} is {m}.']
     if rev:update.reverse()
     latest=PLACES[(k+(5 if hold else 2+(i+j)%3))%8]
     update.append(f'{n} is now at the {latest}.' if not hold else f'now at the {latest} is {n}.')
     if (i+j+k)%2==0:
      update.append(f'{m} is now at the {b}.' if not hold else f'now at the {b} is {m}.');d_final=b
     else:d_final=d
     for who,place in ((n,latest),(m,d_final)):
      q=' '.join(parts+update)+f' where is {who} now?'
      rows.append((q,f'{who} is now at the {place}.'))
 return rows

from torch import nn
class MemoryLM(LM):
 def __init__(self,v,dim,ctx,recurrent):
  super().__init__(v,dim,ctx);self.recurrent=recurrent;self.write=nn.Linear(dim,4);self.value=nn.Linear(dim,dim);self.query=nn.Linear(dim,4);self.key=nn.Linear(dim,dim,bias=False);self.lookup=nn.Linear(dim,dim,bias=False);self.memory_out=nn.Linear(dim,dim,bias=False);nn.init.zeros_(self.memory_out.weight)
 def forward(self,x):
  t=x.size(1);h=self.norm(self.blocks(self.emb(x)+self.pos(torch.arange(t)),mask=self.mask[:t,:t]))
  # Read only the prompt prefix, never teacher-forced answer tokens.
  sep=(x==3).long().argmax(1);pos=torch.arange(t)[None,:];before=(pos<sep[:,None]) & x.ne(0)
  g=self.write(h).sigmoid()*.9*before[:,:,None]
  weights=g/g.sum(1,keepdim=True).clamp_min(1e-6)
  slots=weights.transpose(1,2)@self.value(h)
  if self.recurrent:
   # Query-dependent content lookup over contextual token states, restricted to prompt.
   logits=self.lookup(h)@self.key(h).transpose(1,2)/(h.size(-1)**.5)
   if self.recurrent=='recency':logits=logits+.035*pos[:,None,:]
   if self.recurrent=='query_anchor':
    anchor=h[torch.arange(len(h)),sep];logits=logits+.5*(self.lookup(anchor)[:,None]@self.key(h).transpose(1,2))/(h.size(-1)**.5)
   att=logits.masked_fill(~before[:,None,:],-1e4).softmax(-1)
   read=att@self.value(h)
  else:read=self.query(h).softmax(-1)@slots
  h=h+self.memory_out(read)*(pos>=sep[:,None])[:,:,None]
  return self.head(h)
for seed,trial in ((14701,0),(14702,0),(14701,1)):
 src=next(root.rglob(f'contrastive_replay-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)};ctx=ck['context']
 def ok(r):return all(w in ix for w in words(' '.join(r))) and len(words(' '.join(r)))+3<=ctx
 old,held,novel=corpus();old=[r for r in old if ok(r)];retain=[r for r in held+novel if ok(r)];train=[r for r in examples(False) if ok(r)];test=[r for r in examples(True) if ok(r)];assert train and test and old and retain and not set(train)&set(test)
 groups={}
 for row in test:groups.setdefault(row[0].split(' where is ')[0],[]).append(row)
 histories=list(groups);random.Random(64001).shuffle(histories);validation=[r for h in histories[:32] for r in groups[h]];test=[r for h in histories[32:96] for r in groups[h]];assert len(validation)==64 and len(test)==128 and not {r[0].split(' where is ')[0] for r in validation}&{r[0].split(' where is ')[0] for r in test};random.Random(43002).shuffle(retain);retain=retain[:96]
 # A separate challenge set breaks fixed distances between successive locations.
 def permute(pairs, rng):
  import re
  shuffled=rng.sample(PLACES,len(PLACES))
  table=dict(zip(PLACES,shuffled))
  def change(s):
   return re.sub(r'[a-z]+',lambda m:table.get(m[0],m[0]),s)
  return [(change(q),change(a)) for q,a in pairs]
 chal=random.Random(64002)
 challenge=[r for h in histories[96:160] for r in permute(groups[h],chal)]
 assert len(challenge)==128 and not set(challenge)&set(train+test+validation)
 def make(mode):
  if mode=='plain':
   m=LM(len(v),ck['dim'],ctx);m.load_state_dict(ck['state'])
  else:
   m=MemoryLM(len(v),ck['dim'],ctx,mode if mode in ('retrieval','permuted','contrastive') else False)
   missing,unexpected=m.load_state_dict(ck['state'],strict=False);assert not unexpected and all(k.split('.')[0] in ('write','value','query','memory_out','key','lookup') for k in missing)
  return m
 def enc(q):return [ix[w] for w in words(q)]
 def batch(rs):
  x=[];y=[]
  for q,a in rs:
   pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];x.append(z[:-1]+[0]*(ctx-len(z)+1));y.append([-100]*(len(pre)-1)+z[len(pre):]+[-100]*(ctx-len(z)+1))
  return torch.tensor(x),torch.tensor(y)
 @torch.no_grad()
 def evaluate(m,rs,temp=1.):
  m.eval();exact=0;bs=[]
  for q,a in rs:
   p=[2]+enc(q)+[3];pred=[]
   for _ in range(16):
    z=m(torch.tensor([p[-ctx:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());pred.append(k)
    if k==4:break
    p.append(k)
   exact+=pred==enc(a)+[4]
  # Full-vocabulary multiclass Brier for teacher-forced place tokens only.
  for j in range(0,len(rs),16):
   x,y=batch(rs[j:j+16]);prob=(m(x)/temp).softmax(-1);mask=torch.isin(y,torch.tensor([ix[w] for w in PLACES]))
   if mask.any():bs.extend((prob[mask]-F.one_hot(y[mask],len(v))).square().sum(1).tolist())
  return dict(exact=exact,n=len(rs),place_brier=sum(bs)/len(bs) if bs else None,brier_n=len(bs))
 def audit(m):return dict(two_update=evaluate(m,test),retention=evaluate(m,retain),challenge=evaluate(m,challenge))
 report=dict(protocol='genesis-g64-permutation',seed=seed,trial=trial,parent=pin,updates=200,scope='Synthetic autoregressive location updates. Matched retrieval arms. Place permutation per history, with or without competing entity margin on distinct final locations. Two parent seeds and three fits. Same held histories across fits. Teacher-forced place Brier. No deployment.')
 for mode in ('retrieval','permuted','contrastive'):
  torch.manual_seed(seed+4600+trial*100);m=make(mode);opt=torch.optim.AdamW(m.parameters(),lr=.0005);rr=random.Random(seed+4300+trial*100);other=random.Random(seed+4601+trial*100);m.train();aug=random.Random(seed+6400+trial*100)
  for step in range(200):
   import re
   ids=other.choices(range(len(train)//2),k=8);new=[train[2*i+j] for i in ids for j in (0,1)]
   new=[(re.sub(r'(\w+) is now at the (\w+)\.',r'now at the \2 is \1.',q,count=1) if (j//2+step)%2 else q,a) for j,(q,a) in enumerate(new)]
   new=[(re.sub(r'(\w+) is now at the (\w+)\.',r'now at the \2 is \1.',q) if (j//2+step)%2==0 else q,a) for j,(q,a) in enumerate(new)]
   if mode!='retrieval':
    new=[row for j in range(0,16,2) for row in permute(new[j:j+2],aug)]
   rows=rr.choices(old,k=16)+new;x,y=batch(rows);pred=m(x);weights=1+torch.isin(y,torch.tensor([ix[w] for w in PLACES])).float();losses=F.cross_entropy(pred.transpose(1,2),y,ignore_index=-100,reduction='none');loss=(losses*weights).sum()/(weights*y.ne(-100)).sum()
   if mode=='contrastive':
    pm=torch.isin(y[16:],torch.tensor([ix[w] for w in PLACES]))
    assert (pm.sum(1)==1).all()
    score=pred[16:][pm]
    truth=y[16:][pm]
    other_label=truth.view(-1,2).flip(1).flatten()
    idx=torch.arange(len(truth))
    diff=truth.ne(other_label)
    if diff.any():
     margin=score[idx,truth]-score[idx,other_label]
     loss=loss+.15*F.softplus(-margin[diff]).mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  with torch.no_grad():
   x,y=batch(validation);logits=m(x);mask=torch.isin(y,torch.tensor([ix[w] for w in PLACES]));one=F.one_hot(y[mask],len(v));temperature=min((.75,1.,1.25,1.5,2.,3.),key=lambda t:float(((logits[mask]/t).softmax(-1)-one).square().sum(1).mean()))
  report[mode]=dict(**audit(m),calibrated_two_update=evaluate(m,test,temperature),temperature=temperature,parameters=sum(p.numel() for p in m.parameters()))
  torch.save(dict(state=m.state_dict(),vocab=v,dim=ck['dim'],context=ctx,parent=pin,architecture=mode,temperature=temperature),out/f'{mode}-{seed}-{trial}.pt')
 print(json.dumps(report),flush=True);(out/f'report-{seed}-{trial}.json').write_text(json.dumps(report));assert pin==hashlib.sha256(src.read_bytes()).hexdigest()
