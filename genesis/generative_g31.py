"""G30: paired clause invariance across all update forms. Synthetic only."""
import json,hashlib,random,sys,pathlib,torch,re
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
fresh_groups=[g for g in groups if g[:4] not in seen and g not in previous][1344:1536]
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
 torch.manual_seed(seed+3100);src=next(pathlib.Path(root).rglob(f'g28-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
 ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={s:i for i,s in enumerate(v)};m=LM(len(v),ck['dim'],ck['context']);m.load_state_dict(ck['state'])
 def enc(q):return [ix.get(w,1) for w in words(q)]
 @torch.no_grad()
 def raw_gen(q):
  ids=[2]+enc(q)+[3];res=[]
  for _ in range(24):
   z=m(torch.tensor([ids[-64:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax())
   if k==4:break
   ids.append(k);res.append(v[k])
  return ' '.join(res)
 # Train a neural role selector using initial-clause subject and first-question subject.
 # No location tokens or target answers are provided to the selector.
 names={n:i for i,n in enumerate(NAMES)}
 emb=torch.nn.Embedding(len(names),16);opt=torch.optim.Adam(emb.parameters(),lr=.02)
 tr=[]
 for n,a,_,_,_ in groups[192:1500]:
  tr.extend([(names[n],names[a],names[n],0),(names[n],names[a],names[a],1)])
 t=torch.tensor(tr)
 for _ in range(180):
  z=t[torch.randint(len(t),(64,))];e=emb(z[:,:3]);scores=(e[:,:2]*e[:,2:3]).sum(-1);loss=F.cross_entropy(scores,z[:,3]);opt.zero_grad();loss.backward();opt.step()
 pattern=re.compile(r'^(\w+ is at the \w+\. )(\w+ is at the \w+\. )(where is (\w+) now\?.*)
  n,m,a,b,c=g;first=f'{n} is at the {a}. {m} is at the {b}. where is {n} now?';first=reverse(first,g) if rev else first;prior=gen(first);update=f'now at the {c} is {n}.' if form==2 else f'{n} is now at the {c}.';prefix=f'{first} {prior} {update}'
  answers=[gen(f'{prefix} where is {name} now?')==' '.join(words(f'{name} is now at the {place}.')) for name,place in ((n,c),(m,b))]
  return int(prior==' '.join(words(f'{n} is now at the {a}.'))),sum(answers),int(all(answers))
 def evaluate():
  m.eval()
  scores={k:dict(n=len(rows),exact=sum(gen(q)==' '.join(words(a)) for q,a in rows)) for k,rows in [('fresh_dialogue_order',test),('retention',held),('prior_new_order',new_order),('prior_composition',composition)]};
  for form in (2,3,4,5):
   results=[rollout(g,2 if form==4 else 3 if form==5 else form,form>=4) for g in fresh_groups];scores[f'rollout_{form}']=dict(episodes=len(results),first_correct=sum(x[0] for x in results),followups_correct=sum(x[1] for x in results),both_followups=sum(x[2] for x in results),all_turns=sum(x[0]*x[2] for x in results))
  return scores
,re.S)
 mode='raw';gate_counts=[0,0]
 def gen(q):
  hit=pattern.match(q)
  if mode!='raw' and hit:
   a,b,tail,who=hit.groups();a_name=a.split()[0];b_name=b.split()[0]
   if a_name in names and b_name in names and who in names:
    if mode=='oracle':swap=b_name==who
    else:
     with torch.no_grad():e=emb(torch.tensor([names[a_name],names[b_name],names[who]]));swap=int((e[:2]*e[2]).sum(-1).argmax())==1
     gate_counts[0]+=int(swap==(b_name==who));gate_counts[1]+=1
    if swap:q=b+a+tail
  return raw_gen(q)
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
 results={}
 for mode in ('raw','learned_role_router','oracle_router'):
  results[mode]=evaluate()
 r=dict(protocol='genesis-g31-neural-role-router',seed=seed,results=results,gate_correct=gate_counts[0],gate_n=gate_counts[1],source_hash=pin,scope='frozen G28 decoder; learned role router and explicit clause parser; synthetic templates only; not end-to-end independent general language')
 print(json.dumps(r),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(r));torch.save(emb.state_dict(),out/f'g31-router-{seed}.pt');assert pin==hashlib.sha256(src.read_bytes()).hexdigest()
