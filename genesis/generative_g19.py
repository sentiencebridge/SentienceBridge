"""G19: dialogue-state updates, paired targets and independent ordering. Synthetic only."""
import json,hashlib,random,sys,pathlib,torch
from torch.nn import functional as F
from generative_v147 import LM,words,NAMES,PLACES
from generative_g18 import build
torch.set_num_threads(2)
root,out=sys.argv[1:];out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
old,held,novel,pairs,fresh,unseen,distractor,extra,order,syntax,composition,new_order=build()
rng=random.Random(19001)
groups=[(n,m,a,b,c) for n in NAMES for m in NAMES if n!=m for a in PLACES for b in PLACES if a!=b for c in PLACES if c not in (a,b)]
rng.shuffle(groups)
def dialogue(g,variant):
 n,m,a,b,c=g;first=f'{n} is at the {a}. {m} is at the {b}. where is {n} now?';answer=f'{n} is now at the {a}.'
 prefix=f'{first} {answer} update: {n} is at the {c}.'
 if variant==1:prefix=f'{first} {answer} at the {c} is {n} now.'
 if variant==2:prefix=f'{first} {answer} now at the {c} is {n}.'
 return [(f'{prefix} where is {n} now?',f'{n} is now at the {c}.'),(f'{prefix} where is {m} now?',f'{m} is now at the {b}.')]
train=[r for g in groups[192:1500] for k in (0,1) for r in dialogue(g,k)]
test=[r for g in groups[:192] for r in dialogue(g,2)]
assert not {q for q,a in train}&{q for q,a in test}
for seed in (14701,14702):
 torch.manual_seed(seed+1900);src=next(pathlib.Path(root).rglob(f'g18-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
 ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={s:i for i,s in enumerate(v)};m=LM(len(v),ck['dim'],ck['context']);m.load_state_dict(ck['state'])
 def enc(q):return [ix.get(w,1) for w in words(q)]
 @torch.no_grad()
 def gen(q):
  ids=[2]+enc(q)+[3];res=[]
  for _ in range(24):
   z=m(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);res.append(v[k])
  return ' '.join(res)
 def evaluate():
  m.eval()
  return {k:dict(n=len(rows),exact=sum(gen(q)==' '.join(words(a)) for q,a in rows)) for k,rows in [('fresh_dialogue_order',test),('retention',held),('prior_new_order',new_order),('prior_composition',composition)]}
 before=evaluate()
 def batch(rows):
  X=[];Y=[]
  for q,a in rows:
   pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];assert len(z)<=65
   assert 1 not in z
   X.append(z[:-1]+[0]*(65-len(z)));Y.append([-100]*(len(pre)-1)+z[len(pre):]+[-100]*(65-len(z)))
  return torch.tensor(X),torch.tensor(Y)
 x,y=batch(train);rx,ry=batch(old+extra);opt=torch.optim.AdamW(m.parameters(),lr=.0001)
 for _ in range(600):
  m.train();i=torch.randint(len(x)//2,(24,))*2;i=torch.stack((i,i+1),1).flatten();j=torch.randint(len(rx),(48,));xx=torch.cat((x[i],rx[j]));yy=torch.cat((y[i],ry[j]));loss=F.cross_entropy(m(xx).reshape(-1,len(v)),yy.reshape(-1),ignore_index=-100);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
 after=evaluate();r=dict(protocol='genesis-g19-dialogue',seed=seed,before=before,after=after,train=len(train),source_hash=pin,caveat='Gold previous answer supplied as dialogue context; not independent multi-turn rollout. Held-out order and groups from new curriculum.')
 print(json.dumps(r),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(r));torch.save(dict(state=m.state_dict(),vocab=v,context=ck['context'],dim=ck['dim']),out/f'g19-{seed}.pt');assert pin==hashlib.sha256(src.read_bytes()).hexdigest()
