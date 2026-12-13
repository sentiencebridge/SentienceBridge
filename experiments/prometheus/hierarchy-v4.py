"""V3: learn hierarchical concepts over a frozen V1 vocabulary; finite-domain transfer."""
import importlib,collections,itertools,json,pathlib,random,sys,hashlib
v1=importlib.import_module('concept-induction-v1')
def expand(tokens,lib):return sum((lib[t] for t in tokens),())
def tokenize(raw,lib):
 # Dynamic programming minimum-token decomposition over frozen V1 library.
 dp=[None]*(len(raw)+1);dp[-1]=()
 for i in range(len(raw)-1,-1,-1):
  options=[(k,)+dp[i+len(v)] for k,v in lib.items() if raw[i:i+len(v)]==v and dp[i+len(v)] is not None]
  dp[i]=min(options,key=lambda t:(len(t),t))
 return dp[0]
def discover(root,out):
 bundle=json.loads((root/'library.json').read_text());groups=[]
 for g in bundle['groups']:
  seed=g['seed'];lib={o:(o,) for o in v1.OPS};lib.update({x['id']:tuple(x['ops']) for x in g['concepts']})
  # Structured synthetic supplied successful traces; no claims of autonomous acquisition.
  names=[x['id'] for x in g['concepts']];r=random.Random(seed+5001)
  pairs=[(names[i],names[(i+1)%3]) for i in range(3)]
  raw=[expand((r.choice(v1.OPS),*r.choice(pairs),r.choice(v1.OPS)),lib) for _ in range(120)]
  rows=[tokenize(t,lib) for t in raw];assert all(expand(x,lib)==y for x,y in zip(rows,raw))
  count=collections.Counter(t[i:i+2] for t in rows for i in range(len(t)-1))
  ranked=sorted(count,key=lambda p:(-count[p],p));learned=[]
  for p in ranked:
   ops=expand(p,lib)
   if any(k not in names for k in p) or len(ops)<4 or count[p]<8 or v1.table(ops) in [v1.table(q) for q in lib.values()] or any(v1.table(ops)==tuple(q['table']) for q in learned):continue
   learned.append(dict(id='higher-'+str(len(learned)),children=list(p),ops=list(ops),support=count[p],table=list(v1.table(ops))))
   if len(learned)==3:break
  assert len(learned)==3
  groups.append(dict(seed=seed,base=g['concepts'],higher=learned,training_tables=[list(v1.table(expand(x,lib))) for x in rows]))
 (out/'hierarchy.json').write_text(json.dumps(dict(groups=groups),indent=2))
def evaluate(root,out):
 bundle=json.loads((out/'hierarchy.json').read_text());approved=json.loads((out/'hierarchy-approved.json').read_text());reports=[]
 for g in bundle['groups']:
  seed=g['seed'];r=random.Random(seed+5100);base=[c['ops'] for c in g['base']];higher=[c['ops'] for c in g['higher']]
  assert approved[str(seed)]==[dict(id=c['id'],digest=v1.digest(c)) for c in g['higher']]
  seen={tuple(t) for t in g['training_tables']}|{v1.table(x) for x in v1.traces(seed)}
  placebo=[]
  for _ in range(3):
   for attempt in range(500):
    p=tuple(r.choice(v1.OPS) for _ in range(6))
    if v1.table(p) not in [v1.table(x) for x in higher+base+placebo]:break
   else:raise RuntimeError('placebo')
   placebo.append(list(p))
  modes={'primitive':[],'flat':base,'random_higher':base+placebo,'hierarchical':base+higher}
  cs={k:list(v1.candidates(v,seed+399)) for k,v in modes.items()}
  assert all(len(x)==2400 for x in cs.values())
  for f in ('hierarchy_recombine','random_control'):
   tasks=[]
   for _ in range(10000):
    if len(tasks)==32:break
    if f=='hierarchy_recombine':p=tuple(r.choice(higher))+(r.choice(v1.OPS),)+tuple(r.choice(higher))
    else:p=tuple(r.choice(v1.OPS) for _ in range(r.choice((6,7,8))))
    target=v1.table(p)
    if target in seen:continue
    seen.add(target);fit=r.sample(range(125),8);check=r.sample([i for i in range(125) if i not in fit],16);tasks.append((target,fit,check))
   assert len(tasks)==32
   res={}
   for k,candidates in cs.items():
    vals=[v1.solve(candidates,*t) for t in tasks]
    res[k]=dict(n=len(vals),solved=sum(x[1] for x in vals),false_accepted=sum(x[4] and not x[1] for x in vals),candidate_tests=sum(x[0] for x in vals))
   report=dict(seed=seed,family=f,results=res,scope='hierarchical symbolic compression from raw primitive traces via learned-library tokenization; matched 2400 candidate budget; synthetic motif transfer only')
   print(json.dumps(report),flush=True);reports.append(report)
 (out/'report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':
 mode,root,out=sys.argv[1:];root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 if mode=='discover':discover(root,out)
 elif mode=='evaluate':evaluate(root,out)
 else:raise ValueError(mode)
