"""G30: paired clause invariance across all update forms. Synthetic only."""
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
seen={g[:4] for g in groups[192:1500]}
previous=set(groups[1884:2076])
fresh_groups=[g for g in groups if g[:4] not in seen and g not in previous][1152:1344]
assert len(fresh_groups)==192
def dialogue(g,variant):
 n,m,a,b,c=g;first=f'{n} is at the {a}. {m} is at the {b}. where is {n} now?';answer=f'{n} is now at the {a}.'
 prefix=f'{first} {answer} update: {n} is at the {c}.'
 if variant==1:prefix=f'{first} {answer} at the {c} is {n} now.'
 if variant==2:prefix=f'{first} {answer} now at the {c} is {n}.'
 if variant==3:prefix=f'{first} {answer} {n} is now at the {c}.'
 return [(f'{prefix} where is {n} now?',f'{n} is now at the {c}.'),(f'{prefix} where is {m} now?',f'{m} is now at the {b}.')]
train=[r for g in groups[192:1500] for k in (0,1,2,3) for r in dialogue(g,k)]
# Reverse initial clauses for a bounded subset; retain both target subjects.
def reverse(q,g):
 n,m,a,b,c=g;return q.replace(f'{n} is at the {a}. {m} is at the {b}.',f'{m} is at the {b}. {n} is at the {a}.',1)
train += [(reverse(q,g),a) for g in groups[192:1500] for k in (0,1,2,3) for q,a in dialogue(g,k)]
test=[r for g in fresh_groups for k in (2,3) for r in dialogue(g,k)]
initial=[]
for n,m,a,b,c in groups[192:1500]:
 for subject,place in ((n,a),(m,b)):
  initial.append((f'{n} is at the {a}. {m} is at the {b}. where is {subject} now?',f'{subject} is now at the {place}.'))
initial=list(dict.fromkeys(initial))
initial += [(q.split('. ',2)[1]+'. '+q.split('. ',2)[0]+'. '+q.split('. ',2)[2],a) for q,a in initial]
assert initial
assert not {q for q,a in train}&{q for q,a in test}
for seed in (14701,14702):
 torch.manual_seed(seed+3000);src=next(pathlib.Path(root).rglob(f'g28-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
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
 def rollout(g,form,rev=False):
  n,m,a,b,c=g;first=f'{n} is at the {a}. {m} is at the {b}. where is {n} now?';first=reverse(first,g) if rev else first;prior=gen(first);update=f'now at the {c} is {n}.' if form==2 else f'{n} is now at the {c}.';prefix=f'{first} {prior} {update}'
  answers=[gen(f'{prefix} where is {name} now?')==' '.join(words(f'{name} is now at the {place}.')) for name,place in ((n,c),(m,b))]
  return int(prior==' '.join(words(f'{n} is now at the {a}.'))),sum(answers),int(all(answers))
 def evaluate():
  m.eval()
  scores={k:dict(n=len(rows),exact=sum(gen(q)==' '.join(words(a)) for q,a in rows)) for k,rows in [('fresh_dialogue_order',test),('retention',held),('prior_new_order',new_order),('prior_composition',composition)]};
  for form in (2,3,4,5):
   results=[rollout(g,2 if form==4 else 3 if form==5 else form,form>=4) for g in fresh_groups];scores[f'rollout_{form}']=dict(episodes=len(results),first_correct=sum(x[0] for x in results),followups_correct=sum(x[1] for x in results),both_followups=sum(x[2] for x in results),all_turns=sum(x[0]*x[2] for x in results))
  return scores
 before=evaluate()
 def batch(rows):
  X=[];Y=[]
  for q,a in rows:
   pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];assert len(z)<=65
   assert 1 not in z
   X.append(z[:-1]+[0]*(65-len(z)));Y.append([-100]*(len(pre)-1)+z[len(pre):]+[-100]*(65-len(z)))
  return torch.tensor(X),torch.tensor(Y)
 m.eval();generated=[]
 for g in groups[448:1024]:
  n,mname,a,b,c=g;first=f'{n} is at the {a}. {mname} is at the {b}. where is {n} now?';prior=gen(first);update=f'now at the {c} is {n}.' if len(generated)%4==0 else f'{n} is now at the {c}.';prefix=f'{first} {prior} {update}'
  if len(enc(prefix))+14<=64 and 1 not in enc(prefix):generated.extend([(f'{prefix} where is {name} now?',f'{name} is now at the {place}.') for name,place in ((n,c),(mname,b))])
 x,y=batch(train+generated);ixx,iyy=batch(initial);rx,ry=batch(old+extra);opt=torch.optim.AdamW(m.parameters(),lr=.00004)
 for _ in range(500):
  m.train();i=torch.randint(len(x)//2,(24,))*2;i=torch.stack((i,i+1),1).flatten();j=torch.randint(len(rx),(64,));k=torch.randint(len(ixx),(32,));xx=torch.cat((x[i],rx[j],ixx[k]));yy=torch.cat((y[i],ry[j],iyy[k]));loss=F.cross_entropy(m(xx).reshape(-1,len(v)),yy.reshape(-1),ignore_index=-100);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
 after=evaluate();r=dict(protocol='genesis-g30-paired-invariance',seed=seed,before=before,after=after,train=len(train),source_hash=pin,caveat='Fresh evaluation slice; earlier replay overlap not ruled out. Reversed clause composition diagnostic; prior training overlap not excluded.')
 print(json.dumps(r),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(r));torch.save(dict(state=m.state_dict(),vocab=v,context=ck['context'],dim=ck['dim']),out/f'g30-{seed}.pt');assert pin==hashlib.sha256(src.read_bytes()).hexdigest()
