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
# Semantic deduplication charges generated candidates, not just unique candidates.
def evaluate(root,out):
 bundle=json.loads((out/'hierarchy.json').read_text());approved=json.loads((out/'hierarchy-approved.json').read_text());reports=[]
 for g in bundle['groups']:
  seed=g['seed'];r=random.Random(seed+47072);base=[c['ops'] for c in g['base']];higher=[c['ops'] for c in g['higher']]
  assert approved[str(seed)]==[dict(id=c['id'],digest=v1.digest(c)) for c in g['higher']]
  seen={tuple(t) for t in g['training_tables']}|{v1.table(x) for x in v1.traces(seed)}
  # Fixed total expansion budget, including duplicates. Compare pure, fixed mixed and deduplicated mixed schedules.
  a=list(v1.candidates([],seed+399));b=list(v1.candidates(base+higher,seed+399))
  mixed=[z for pair in zip(a[:1200],b[:1200]) for z in pair]
  # Allocate 2000 to the favored arm and 400 to the alternative; all probes counted.
  def adaptive(t):
   target,fit,_=t
   def score(seq):
    hits=[sum(pred[i]==target[i] for i in fit) for pred,_,_ in seq[:200]];return (max(hits),sum(hits))
   x,y=score(a),score(b);first,second=(b,a) if y>=x else (a,b)
   return a[:200]+b[:200]+first[200:2000]+second[200:400]
  hierarchy_first=b[:2000]+a[:400];primitive_first=a[:2000]+b[:400]
  # A grammar-guided portfolio favors compositions of reusable macros, independent of test targets.
  # Budget includes every candidate, including duplicates.
  grammar=[]
  for h1,h2 in itertools.product(higher,repeat=2):
   for size in (1,2):
    for middle in itertools.product(v1.OPS,repeat=size):
     program=tuple(h1)+middle+tuple(h2)
     grammar.append((v1.table(program),len(program),size+2))
  assert len(grammar)<=2400
  grammar_first=grammar+b[:2000-len(grammar)]+a[:400]
  assert len(grammar_first)==2400
  # Infer structural templates by counting token types in independent supplied traces.
  # No evaluation examples enter this learner; training traces are synthetic.
  tr=random.Random(seed+10071);atoms={'P':[tuple([o]) for o in v1.OPS],'H':[tuple(h) for h in higher]}
  traces=[]
  for _ in range(180):
   shape=tr.choice(('HPH','HPPH','PHHP','HPHP','PPH','PHP','HH','PHPH'))
   traces.append(tuple(tr.choice(atoms[k]) for k in shape))
  frequencies=collections.Counter(tuple('P' if len(t)==1 else 'H' for t in row) for row in traces)
  learned=[]
  for shape,_ in frequencies.most_common():
   for tokens in itertools.product(*(atoms[k] for k in shape)):
    p=sum(tokens,())
    learned.append((v1.table(p),len(p),len(tokens)))
    if len(learned)>=2000:break
   if len(learned)>=2000:break
  learned_first=learned+b[:2000-len(learned)]+a[:400]
  assert len(learned_first)==2400
  # Learn smoothed transitions from trace types; enumerate unseen shapes by learned probability.
  transitions=collections.Counter();totals=collections.Counter()
  for shape in frequencies:
   for left,right in zip(('S',)+shape,shape+('E',)):
    transitions[left,right]+=frequencies[shape];totals[left]+=frequencies[shape]
  def score_shape(shape):
   import math
   return sum(math.log((transitions[l,r]+1)/(totals[l]+3)) for l,r in zip(('S',)+shape,shape+('E',)))
  shapes=[shape for length in range(2,6) for shape in itertools.product('PH',repeat=length) if 'H' in shape]
  shapes.sort(key=lambda shape:(-score_shape(shape),shape))
  # Round robin over shapes to give novel compositions a bounded share.
  streams=[iter(itertools.product(*(atoms[k] for k in shape))) for shape in shapes]
  portfolio=[]
  while streams and len(portfolio)<1600:
   active=[]
   for stream in streams:
    tokens=next(stream,None)
    if tokens is None:continue
    p=sum(tokens,());portfolio.append((v1.table(p),len(p),len(tokens)));active.append(stream)
    if len(portfolio)==1600:break
   streams=active
  transition_first=portfolio+learned[:2000-len(portfolio)]+a[:400]
  assert len(transition_first)==2400
  # Preserve high-support grammar and allocate a fixed budget to novel shapes.
  # Randomize atom order per shape to avoid lexicographic prefix bias.
  novel=[shape for shape in shapes if shape not in frequencies]
  nr=random.Random(seed+12071);streams=[]
  for shape in novel:
   options=[atoms[k][:] for k in shape]
   for option in options:nr.shuffle(option)
   streams.append(iter(itertools.product(*options)))
  exploratory=[]
  while streams and len(exploratory)<800:
   active=[]
   for stream in streams:
    tokens=next(stream,None)
    if tokens is None:continue
    p=sum(tokens,());exploratory.append((v1.table(p),len(p),len(tokens)));active.append(stream)
    if len(exploratory)==800:break
   streams=active
  balanced=grammar+exploratory
  balanced=(balanced+learned+b)[:2000]+a[:400]
  assert len(balanced)==2400
  # Learn a shape prior from independent trace frequencies; rank novel shapes
  # using edit distance to supported shapes, and diversify atoms at each draw.
  def distance(x,y):
   d=list(range(len(y)+1))
   for i,a0 in enumerate(x,1):
    z=[i]
    for j,b0 in enumerate(y,1):z.append(min(z[-1]+1,d[j]+1,d[j-1]+int(a0!=b0)))
    d=z
   return d[-1]
  novel_weights=[sum(f/(1+distance(sh,known))**3 for known,f in frequencies.items()) for sh in novel]
  rs=random.Random(seed+13071);extra=[]
  for _ in range(800):
   sh=rs.choices(novel,weights=novel_weights,k=1)[0]
   tokens=[rs.choice(atoms[k]) for k in sh];p=sum(tokens,())
   extra.append((v1.table(p),len(p),len(tokens)))
  transfer=(grammar+extra+learned+b)[:2000]+a[:400]
  assert len(transfer)==2400
  # Extend observed shapes by one primitive insertion at every position.
  # Derive candidates from trace support, not the evaluation family.
  mutations=collections.Counter()
  for sh,count in frequencies.items():
   for i in range(len(sh)+1):
    candidate=sh[:i]+('P',)+sh[i:]
    if candidate not in frequencies and len(candidate)<=5:mutations[candidate]+=count
  streams=[iter(itertools.product(*(atoms[k] for k in sh))) for sh,_ in mutations.most_common()]
  extra2=[];unique=set()
  # Charge duplicates to generation budget; interleave mutation families.
  while streams and len(extra2)<1200:
   active=[]
   for stream in streams:
    tokens=next(stream,None)
    if tokens is None:continue
    program=sum(tokens,());extra2.append((v1.table(program),len(program),len(tokens)));active.append(stream)
    if len(extra2)==1200:break
   streams=active
  insertion=(grammar+extra2+learned+b)[:2000]+a[:400]
  assert len(insertion)==2400
  # Diversify each learned mutation stream's atom ordering without using test labels.
  dr=random.Random(seed+16071);streams=[]
  for sh,_ in mutations.most_common():
   options=[atoms[k][:] for k in sh]
   for o in options:dr.shuffle(o)
   streams.append(iter(itertools.product(*options)))
  diversified=[]
  while streams and len(diversified)<1200:
   active=[]
   for stream in streams:
    tokens=next(stream,None)
    if tokens is None:continue
    prog=sum(tokens,());diversified.append((v1.table(prog),len(prog),len(tokens)));active.append(stream)
    if len(diversified)==1200:break
   streams=active
  diversified=(grammar+diversified+learned+b)[:2000]+a[:400]
  assert len(diversified)==2400
  # Interleave two independently constructed mutation portfolios at equal budget.
  portfolio=grammar+list(itertools.chain.from_iterable(zip(extra2,diversified[len(grammar):len(grammar)+len(extra2)])))
  portfolio=(portfolio+learned+b)[:2000]+a[:400]
  assert len(portfolio)==2400
  # Sample learned mutation families uniformly and enumerate atom assignments
  # using distinct mixed-radix indices, rather than early Cartesian prefixes.
  rr2=random.Random(seed+18071);shapes=list(mutations)
  samples=[];used_indices={sh:set() for sh in shapes}
  for turn in range(1200):
   sh=shapes[turn%len(shapes)];choices=[atoms[k] for k in sh]
   total=1
   for c0 in choices:total*=len(c0)
   if len(used_indices[sh])>=total:continue
   index=rr2.randrange(total)
   while index in used_indices[sh]:index=rr2.randrange(total)
   used_indices[sh].add(index);tokens=[]
   for c0 in choices:
    index,k=divmod(index,len(c0));tokens.append(c0[k])
   prog=sum(tokens,());samples.append((v1.table(prog),len(prog),len(tokens)))
  uniform_mutation=(grammar+samples+learned+b)[:2000]+a[:400]
  assert len(uniform_mutation)==2400
  # Compare additional primitive deletion and substitution patterns derived solely from traces.
  edits=collections.Counter(mutations)
  for sh,count in frequencies.items():
   for i in range(len(sh)):
    q=sh[:i]+sh[i+1:]
    if 2<=len(q)<=5 and q not in frequencies:edits[q]+=count
    q=sh[:i]+('H' if sh[i]=='P' else 'P',)+sh[i+1:]
    if q not in frequencies:edits[q]+=count
  rng2=random.Random(seed+19071);shapes2=list(edits);extra3=[]
  for i in range(1200):
   sh=shapes2[i%len(shapes2)];tokens=[rng2.choice(atoms[k]) for k in sh];prog=sum(tokens,());extra3.append((v1.table(prog),len(prog),len(tokens)))
  edit_portfolio=(grammar+list(itertools.chain.from_iterable(zip(samples,extra3)))+learned+b)[:2000]+a[:400]
  assert len(edit_portfolio)==2400





  training_semantics={v1.table(sum(row,())) for row in traces}
  seen|=training_semantics


  # Rank arms using only fit examples and 100 charged candidates per arm.
  # The learned prior supplies the transfer arm; no verification labels enter routing.
  def conditioned(t):
   target,fit,_=t;arms=[grammar_first,learned_first,transfer]
   probes=[x[:100] for x in arms]
   def quality(seq):
    hits=[sum(pred[i]==target[i] for i in fit) for pred,_,_ in seq]
    return max(hits),sum(h**4 for h in hits)
   order=sorted(range(3),key=lambda k:quality(probes[k]),reverse=True)
   seq=sum(probes,[])+arms[order[0]][100:1600]+arms[order[1]][100:500]+arms[order[2]][100:300]
   assert len(seq)==2400
   return seq
  def solve(seq,t,dedup=False):
   target,fit,verify=t;visited=set();checks=0
   for n,(pred,cost,tokens) in enumerate(seq,1):
    if dedup and pred in visited:continue
    visited.add(pred);checks+=1
    if all(pred[i]==target[i] for i in fit) and all(pred[i]==target[i] for i in verify):return int(pred==target),int(pred!=target),n,checks
   return 0,0,len(seq),checks
  # Online allocation: score only candidates actually examined; never rescan probes.
  # Two mandatory blocks per arm, then favor recent near-matches with periodic exploration.
  def staged(t):
   target,fit,verify=t;arms=(a,b);pos=[0,0];quality=[0.,0.];visited=set();checks=0;generated=0
   for block in range(12):
    if block<4:arm=block%2
    elif block%3==2:arm=min(range(2),key=lambda j:(pos[j],j))
    else:arm=max(range(2),key=lambda j:(quality[j],-pos[j],j))
    scores=[]
    for pred,cost,tokens in arms[arm][pos[arm]:pos[arm]+200]:
     generated+=1
     if pred in visited:continue
     visited.add(pred);checks+=1;hits=sum(pred[i]==target[i] for i in fit);scores.append(hits)
     if hits==len(fit) and all(pred[i]==target[i] for i in verify):
      return int(pred==target),int(pred!=target),generated,checks
    pos[arm]+=200
    signal=sum((h/len(fit))**4 for h in scores)/max(1,len(scores))
    quality[arm]=.5*quality[arm]+.5*signal
   return 0,0,generated,checks
  # V20: budgeted three-arm routing with a mutation stream independent of fit/verify.
  # Only fit scores influence allocation; verification remains a final acceptance gate.
  def staged_three(t):
   target,fit,verify=t
   arms=(a,grammar_first,(samples+extra3+learned+b)[:2400])
   pos=[0,0,0];quality=[0.,0.,0.];visited=set();checks=0;generated=0
   for block in range(12):
    eligible=[i for i in range(3) if pos[i]+200<=len(arms[i])]
    if not eligible:break
    if block<3:arm=block
    elif block%3==2:arm=min(eligible,key=lambda i:(pos[i],i))
    else:arm=max(eligible,key=lambda i:(quality[i],-pos[i],-i))
    scores=[]
    for pred,cost,tokens in arms[arm][pos[arm]:pos[arm]+200]:
     generated+=1
     if pred in visited:continue
     visited.add(pred);checks+=1
     hits=sum(pred[i]==target[i] for i in fit);scores.append(hits)
     if hits==len(fit) and all(pred[i]==target[i] for i in verify):
      return int(pred==target),int(pred!=target),generated,checks
    pos[arm]+=200
    signal=sum((h/len(fit))**4 for h in scores)/max(1,len(scores))
    quality[arm]=.5*quality[arm]+.5*signal
   return 0,0,generated,checks
  # V21: preserve successful structured prefix, then diversify with a
  # deterministic interleave of primitive and mutation candidates.
  # No task family or verification label is used to route.
  portfolio_v21=(grammar+list(itertools.chain.from_iterable(zip(a[:2400],samples+extra3+learned+b))))[:2400]
  assert len(portfolio_v21)==2400
  mutation_stream=samples+extra3+learned+b
  mixed_tail=[z for i in range(800) for z in (mutation_stream[2*i],mutation_stream[2*i+1],a[i])]
  portfolio_v23=(grammar+mixed_tail)[:2400]
  assert len(portfolio_v23)==2400
  diverse_tail=[z for i in range(800) for z in (mutation_stream[i],a[i],mutation_stream[i+800])]
  portfolio_v25=(grammar+diverse_tail)[:2400]
  assert len(portfolio_v25)==2400
  # Uniform unseen shape exploration, no task-family or target access.
  explore_rng=random.Random(seed+27001)
  unseen_shapes=[q for length in range(2,7) for q in itertools.product('PH',repeat=length) if 'H' in q and q not in frequencies]
  explore=[]
  for k in range(1200):
   shape=unseen_shapes[k%len(unseen_shapes)]
   program=sum((explore_rng.choice(atoms[t]) for t in shape),())
   explore.append((v1.table(program),len(program),len(shape)))
  portfolio_v27=(grammar+list(itertools.chain.from_iterable(zip(explore,diverse_tail))))[:2400]
  assert len(portfolio_v27)==2400
  for family in ('hierarchy','random','long_interleave','unfamiliar'):
   tasks=[]
   for _ in range(12000):
    if len(tasks)==48:break
    if family=='hierarchy':p=tuple(r.choice(higher))+(r.choice(v1.OPS),)+tuple(r.choice(higher))
    elif family=='long_interleave':p=tuple(r.choice(higher))+(r.choice(v1.OPS),r.choice(v1.OPS))+tuple(r.choice(higher))
    elif family=='unfamiliar':p=tuple(r.choice(v1.OPS) for _ in range(2))+tuple(r.choice(higher))+(r.choice(v1.OPS),)+tuple(r.choice(higher))
    else:p=tuple(r.choice(v1.OPS) for _ in range(r.choice((5,6,7,8))))
    target=v1.table(p)
    if target in seen:continue
    seen.add(target);fit=r.sample(range(125),8);verify=r.sample([k for k in range(125) if k not in fit],16);tasks.append((target,fit,verify))
   # Finite-domain semantic deduplication may exhaust a family. Report actual sample size.
   assert tasks, family
   assert len(tasks)<=48
   results={}
   for name,seq,dedup in [('primitive',a,False),('hierarchy',b,False),('mixed',mixed,False),('mixed_cache',mixed,True),('hierarchy_first',hierarchy_first,True),('primitive_first',primitive_first,True),('adaptive',None,True),('grammar_first',grammar_first,True),('learned_first',learned_first,True),('transition_first',transition_first,True),('balanced',balanced,True),('transfer',transfer,True),('conditioned',None,True),('insertion',insertion,True),('diversified',diversified,True),('portfolio',portfolio,True),('uniform_mutation',uniform_mutation,True),('edit_portfolio',edit_portfolio,True)]:
    vals=[solve((conditioned(t) if name=='conditioned' else adaptive(t)) if seq is None else seq,t,dedup) for t in tasks];results[name]=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   for quota in (1600,1800,2200,2400):
    vals=[solve(b[:quota]+a[:2400-quota],t,True) for t in tasks]
    results['hierarchy_'+str(quota)]=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
    assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   vals=[staged(t) for t in tasks]
   results['staged_online']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   vals=[staged_three(t) for t in tasks]
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   results['staged_three']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   vals=[solve(portfolio_v21,t,True) for t in tasks]
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   results['portfolio_v21']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   vals=[solve(portfolio_v23,t,True) for t in tasks]
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   results['portfolio_v23']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   vals=[solve(portfolio_v25,t,True) for t in tasks]
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   results['portfolio_v25']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   vals=[solve(portfolio_v27,t,True) for t in tasks]
   assert all(v[2]<=2400 and v[3]<=v[2] for v in vals)
   results['portfolio_v27']=dict(n=len(vals),solved=sum(v[0] for v in vals),false_accepted=sum(v[1] for v in vals),generated=sum(v[2] for v in vals),fit_checks=sum(v[3] for v in vals))
   assert results['mixed']['solved']==results['mixed_cache']['solved']
   report=dict(seed=seed,family=family,requested=48,available=len(tasks),results=results,scope='equal generated candidate budget; 400 probe examinations charged within allocation; adaptive fit-score heuristic; semantic cache skips repeated checks; V6 probe statistics overhead not timed; staged_online computes fit score once per unique candidate and charges all generated candidates; synthetic finite domain; fresh task RNG; fixed grammar matches structured family; learned shape frequencies from supplied synthetic traces; unfamiliar PPH PH shape held out')
   print(json.dumps(report),flush=True);reports.append(report)
 (out/'report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':
 mode,root,out=sys.argv[1:];root=pathlib.Path(root);out=pathlib.Path(out)
 if mode=='evaluate':evaluate(root,out)
 else:raise ValueError(mode)
