"""G37: learned sentence boundaries and relational token selection with frozen G28 language model."""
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
fresh_groups=[g for g in groups if g[:4] not in seen and g not in previous][1920:2112]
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
 torch.manual_seed(seed+3700);src=next(pathlib.Path(root).rglob(f'g28-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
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
 # Learn swap/no-swap from raw token prefix, without extracting names.
 # A fixed template boundary is retained for permutation; no regex parsing.
 class Router(torch.nn.Module):
  def __init__(self):
   super().__init__();self.emb=torch.nn.Embedding(len(v),32);self.proj=torch.nn.Linear(32,32,bias=False);self.boundary=torch.nn.GRU(32,24,batch_first=True,bidirectional=True);self.boundary_head=torch.nn.Linear(48,3);self.selector=torch.nn.Sequential(torch.nn.Linear(32,24),torch.nn.Tanh(),torch.nn.Linear(24,1))
  def boundaries(self,x):return self.boundary_head(self.boundary(self.emb(x))[0])
  def forward(self,x):
   # Template positions supplied, shared embedding and attention score; no identity comparison at inference.
   e=self.emb(x);b=self.boundaries(x).softmax(-1);segments=[(e,b[:,:,i:i+1]) for i in range(3)]
   z=[]
   for s,mask in segments:
    a=(self.selector(s)+mask.clamp_min(1e-8).log()+(x!=0).unsqueeze(-1).float().clamp_min(1e-8).log()).softmax(1);z.append(F.normalize(self.proj((a*s).sum(1)),dim=-1))
   return torch.stack([(z[0]*z[2]).sum(-1),(z[1]*z[2]).sum(-1)],1)*10
 # Variable length supervised prefixes with padding ignored by attention.
 router=Router();opt=torch.optim.Adam(router.parameters(),lr=.004)
 pair_keys=sorted({tuple(sorted(g[:2])) for g in groups});held_pairs=set(pair_keys[::4])
 def sample(g,forms,swap,who):
  n,b,a,loc,_=g
  clauses=[forms[0].format(n=n,p=a),forms[1].format(n=b,p=loc)]
  if swap:clauses.reverse()
  tail=f'where is {who} now?'
  tokens=[enc(t) for t in clauses+[tail]]
  labels=[i for i,t in enumerate(tokens) for _ in t]
  return sum(tokens,[]),labels,int((who==b)^swap)
 forms=['{n} is at the {p}.','{n} is now at the {p}.','at the {p} is {n}.','now at the {p} is {n}.']
 def pack(rows):
  width=max(len(r[0]) for r in rows)
  return torch.tensor([x+[0]*(width-len(x)) for x,y,z in rows]),torch.tensor([y+[-100]*(width-len(y)) for x,y,z in rows]),torch.tensor([z for x,y,z in rows])
 rng=random.Random(seed+3800)
 train_groups=[g for g in groups[192:1500] if tuple(sorted(g[:2])) not in held_pairs]
 for step in range(750):
  rows=[]
  for _ in range(32):
   g=rng.choice(train_groups);f=rng.choice([(0,0),(1,0),(0,2),(2,1)]);rows.append(sample(g,[forms[i] for i in f],rng.choice([False,True]),rng.choice(g[:2])))
  rx,by,ry=pack(rows);loss=F.cross_entropy(router(rx),ry)+.5*F.cross_entropy(router.boundaries(rx).transpose(1,2),by);opt.zero_grad();loss.backward();opt.step()
 width=len(enc(f'{NAMES[0]} is at the {PLACES[0]}. {NAMES[1]} is at the {PLACES[1]}. where is {NAMES[0]} now?'))
 variable={}
 for name,f in [('seen_form',(1,0)),('held_combination',(1,2)),('held_long_form',(3,3))]:
  rows=[sample(g,[forms[i] for i in f],swap,who) for g in [g for g in groups if tuple(sorted(g[:2])) in held_pairs][:128] for swap in (False,True) for who in g[:2]]
  xx,yy,zz=pack(rows)
  with torch.no_grad():pred=router(xx).argmax(1);bp=router.boundaries(xx).argmax(-1)
  variable[name]=dict(correct=int((pred==zz).sum()),n=len(rows),boundary_correct=int(((bp==yy)&(yy!=-100)).sum()),boundary_n=int((yy!=-100).sum()))
 pattern=re.compile(r'^(\w+ is at the \w+\. )(\w+ is at the \w+\. )(where is (\w+) now\?.*)$',re.S)
 mode='raw';gate_counts=[0,0]
 def gen(q):
  hit=pattern.match(q)
  if mode!='raw' and hit:
   a,b,tail,who=hit.groups()
   if len(enc(a+b+tail))>=width:
    if mode=='oracle_router':swap=b.split()[0]==who
    else:
     with torch.no_grad():swap=int(router(torch.tensor([enc(q)[:width]])).argmax())==1
     gate_counts[0]+=int(swap==(b.split()[0]==who));gate_counts[1]+=1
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
 for mode in ('raw','learned_role_router','oracle_router'):results[mode]=evaluate()
 r=dict(protocol='genesis-g38-variable-segments',seed=seed,variable=variable,results=results,gate_correct=gate_counts[0],gate_n=gate_counts[1],scope='held subject pairs and held template combinations; variable prefix router only; frozen G28 decoder uses original regex and fixed prefix for rollout')
 print(json.dumps(r),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(r));torch.save(router.state_dict(),out/f'g38-router-{seed}.pt');assert pin==hashlib.sha256(src.read_bytes()).hexdigest()
