"""Genesis V58: independent decoder curriculum versus equal-update replay control.
Frozen V55 input; broaden four semantic families while retaining V50 examples."""
import sys,pathlib,torch,random,json,hashlib
from torch.nn import functional as F
sys.path.insert(0,'genesis-source/genesis')
from generative_v147 import LM,words,NAMES,PLACES,OBJECTS,COLORS,corpus
torch.set_num_threads(2)
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
for seed in (11503,11504):
 path=next(root.rglob(f'curriculum-{seed}.pt'));pin=hashlib.sha256(path.read_bytes()).hexdigest()
 ck=torch.load(path,weights_only=True);vocab=ck['vocab'];ix={w:i for i,w in enumerate(vocab)}
 def eligible(row):return all(w in ix for w in words(' '.join(row))) and len(words(' '.join(row)))+3<=ck['context']
 rawtrain,rawtest,novel=corpus();known={q for q,a in rawtrain+rawtest+novel}
 replay=[r for r in rawtrain if eligible(r)]
 old=[r for r in rawtest+novel if eligible(r) and r not in set(rawtrain)]
 random.Random(5000).shuffle(old);old=old[:96]
 train=[];held=[];fresh=[];old_curriculum=[];families={};front=[];memtrain=[];memheld=[];para=[];paraheld=[];memextra=[];memextraheld=[]
 for i,n in enumerate(NAMES):
  for j,p in enumerate(PLACES):
   for k,o in enumerate(OBJECTS):
    c=COLORS[(i+j+k)%len(COLORS)];a=f'{n} found a {c} {o}.'
    oldrows=[(f'in the {p}, {n} found a {c} {o}. what did {n} find?',a),(f'{n} found a {c} {o} near the {p}. what did {n} find?',a)]
    split=(i+2*j+3*k)%5==0
    if not split:old_curriculum.extend(r for r in oldrows if eligible(r) and r[0] not in known)
    # New question forms, varied semantic families; third form held entirely out.
    other=NAMES[(i+1)%len(NAMES)];prev=PLACES[(j+1)%len(PLACES)]
    blocks=[
     ('find',[(f'{n} found a {c} {o} near the {p}. tell me what {n} found.',a),(f'near the {p}, {n} found a {c} {o}. tell me what {n} found.',a),(f'what did {n} find? {n} found a {c} {o} near the {p}.',a)]),
     ('location',[(f'near the {p} lives {n}. where does {n} live?',f'{n} lives near the {p}.'),(f'{n} lives near the {p}. tell me where {n} lives.',f'{n} lives near the {p}.'),(f'where does {n} live? {n} lives near the {p}.',f'{n} lives near the {p}.')]),
     ('transfer',[(f'{n} found a {o}. {n} gave it to {other}. who has it now?',f'{other} has the {o} now.'),(f'{n} found a {o}. then {n} gave it to {other}. tell me who has it now.',f'{other} has the {o} now.'),(f'who has it now? {n} found a {o}. then {n} gave it to {other}.',f'{other} has the {o} now.')]),
     ('movement',[(f'from the {prev} to the {p}, {n} moved. where are they now?',f'they are now at the {p}.'),(f'{n} moved from the {prev} to the {p}. tell me where they are now.',f'they are now at the {p}.'),(f'where are they now? {n} moved from the {prev} to the {p}.',f'they are now at the {p}.')])]
    for family,rows in blocks:
     # Location and movement do not depend on object: hold by entity/place.
     hs=(i+2*j)%5==0 if family in ('location','movement') else (i+3*k)%5==0 if family=='transfer' else split
     for z,row in enumerate(rows):
      if eligible(row) and row[0] not in known:
       if z<2:(held if hs else train).append(row)
       elif hs:fresh.append(row)
       else:front.append(row)
       families[row[0]]=family
     # Rearrange the learned question into an independently held fourth form.
     q,a0=rows[1];parts=q.split('. ')
     if len(parts)>=2:
      row=(parts[-1]+'. '+'. '.join(parts[:-1])+'.',a0)
      if eligible(row) and row[0] not in known:(paraheld if hs else para).append(row)
 locs=('grove','river','tower','forest','orchard','harbor','meadow','canyon')
 for i,n in enumerate(NAMES):
  for hold in (False,True):
   allowed=[v for j,v in enumerate(locs) if ((i+j)%3==0)==hold]
   for ai,a in enumerate(allowed):
    for b in allowed[ai+1:]:
     c=next(v for v in locs if v not in (a,b));d=NAMES[(i+(3 if hold else 1))%len(NAMES)]
     for u,v in [(a,b),(b,a)]:
      q=f'{n} was at the {c}. update: {n} is at the {u}. update: {d} is at the {c}. update: {n} is at the {v}. '+(f'tell me where {n} is now.' if hold else f'where is {n} now?')
      row=(q,f'{n} is now at the {v}.')
      if eligible(row):(memheld if hold else memtrain).append(row)
      # Balance both query phrasings and noise positions; held entity-location pairs remain excluded.
      for question in (f'where is {n} now?',f'tell me where {n} is now.'):
       q2=f'{n} was at the {c}. update: {n} is at the {u}. update: {n} is at the {v}. update: {d} is at the {c}. '+question
       r2=(q2,row[1])
       if eligible(r2):(memextraheld if hold else memextra).append(r2)
 para=list(dict.fromkeys(para));paraheld=list(dict.fromkeys(paraheld));memextra=list(dict.fromkeys(memextra));memextraheld=list(dict.fromkeys(memextraheld))
 assert front and memtrain and memheld and para and paraheld and memextra and memextraheld
 assert not set(para)&set(paraheld) and not set(memextra)&set(memextraheld)
 random.Random(5301).shuffle(paraheld);paraheld=paraheld[:128]
 assert not set(memtrain)&set(memheld)
 replay=list(dict.fromkeys(replay+old_curriculum));train=list(dict.fromkeys(train));held=list(dict.fromkeys(held));fresh=list(dict.fromkeys(fresh))
 assert train and held and fresh,(len(train),len(held),len(fresh))
 assert not {q for q,a in train+replay}&{q for q,a in held+fresh}
 for rows in (held,fresh):
  random.Random(5101).shuffle(rows);rows[:]=[r for family in sorted(set(families.values())) for r in [v for v in rows if families[v[0]]==family][:32]]
 assert len(set(families[q] for q,a in held))>=3
 # Fresh two-entity counterfactual prompts with independent held surface.
 newtrain=[];newfront=[];newheld=[];newcontrast=[];newform=[];reversed_train=[];novel_pairs=[]
 for j,n in enumerate(NAMES):
  for k,d in enumerate(NAMES):
   if n==d:continue
   for a,b in zip(locs,locs[1:]+locs[:1]):
    for who,where in ((n,a),(d,b)):
     q=f'{n} is at the {a}. {d} is at the {b}. where is {who} now?'
     qh=f'tell me where {who} is now. {n} is at the {a}. {d} is at the {b}.'
     row=(q,f'{who} is now at the {where}.');hr=(qh,row[1])
     if (j+2*k)%4==0:
      if eligible(hr) and qh not in known:newheld.append(hr)
      if eligible(row) and q not in known:newcontrast.append(row)
     else:
      if eligible(row) and q not in known:newtrain.append(row)
      if eligible(hr) and qh not in known:newfront.append(hr)
     if (j+2*k)%4==0:
      r3=(f'where is {who} now? {d} is at the {b}. {n} is at the {a}.',row[1])
      if eligible(r3) and r3[0] not in known:newform.append(r3)
     else:
      r3=(f'where is {who} now? {d} is at the {b}. {n} is at the {a}.',row[1])
      if eligible(r3) and r3[0] not in known:reversed_train.append(r3)
 newtrain=list(dict.fromkeys(newtrain));newheld=list(dict.fromkeys(newheld));newcontrast=list(dict.fromkeys(newcontrast))
 assert newtrain and newheld and newcontrast
 assert not {q for q,a in newheld+newcontrast}&{q for q,a in replay+train+front+para+memtrain+memextra+newtrain}
 assert newfront and newform
 assert not {q for q,a in newfront}&{q for q,a in newheld+newform+newcontrast}
 for j,n in enumerate(NAMES):
  for k,d in enumerate(NAMES):
   if n==d or (j+2*k)%4!=0:continue
   for l,a in enumerate(locs):
    b=locs[(l+3)%len(locs)]
    for who,where in ((n,a),(d,b)):
     q=f'where is {who} now? {d} is at the {b}. {n} is at the {a}.';r=(q,f'{who} is now at the {where}.')
     if eligible(r) and q not in known:novel_pairs.append(r)
 assert reversed_train and novel_pairs
 assert not {q for q,a in reversed_train+newtrain+newfront+replay+train+front+para+memtrain+memextra}&{q for q,a in novel_pairs+newform}
 for rs in (newheld,newcontrast,newform,novel_pairs):random.Random(6007).shuffle(rs);del rs[128:]
 def make():
  m=LM(len(vocab),ck['dim'],ck['context']);m.load_state_dict(ck['state']);return m
 def encode(row):
  q,a=row;return [2]+[ix[w] for w in words(q)]+[3],[ix[w] for w in words(a)]+[4]
 def batch(rows):
  enc=[encode(r) for r in rows];size=max(len(p)+len(a)-1 for p,a in enc);xs=[];ys=[]
  for p,a in enc:
   z=p+a;pad=size-len(z)+1;xs.append(z[:-1]+[0]*pad);ys.append([-100]*(len(p)-1)+a+[-100]*pad)
  return torch.tensor(xs),torch.tensor(ys)
 @torch.no_grad()
 def evaluate(m,rows):
  m.eval();exact=0
  for row in rows:
   p,a=encode(row);g=[]
   for _ in range(24):
    z=m(torch.tensor([p[-ck['context']:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());g.append(k)
    if k==4:break
    p.append(k)
   exact+=g==a
  return dict(exact=exact,n=len(rows))
 def audit(m):return {k:evaluate(m,v) for k,v in [('old',old),('held_composition',held),('held_surface',fresh),('held_memory',memheld),('held_paraphrase',paraheld),('held_memory_noise',memextraheld),('fresh_query_first',newheld),('fresh_two_entity',newcontrast),('unseen_reversed_form',newform),('novel_location_pairs',novel_pairs)]}
 report=dict(protocol='genesis-v60-balanced-memory',seed=seed,baseline=audit(make()),training_n=len(train),updates=180,promotion=False,checkpoint_sha256=pin,scope='matched updates and synthetic entity-pair split; matched balanced replay, matched two reversed examples and additional memory replay versus standard curriculum; new location pair holdout; prior private memory and integrated checkpoints untouched')
 teacher=make().eval()
 for mode in ('replay_control','curriculum','balanced_memory'):
  torch.manual_seed(seed+5000);m=make();m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0004);rr=random.Random(seed+5001);other=random.Random(seed+5002)
  for _ in range(180):
   rows=rr.choices(replay,k=8)+other.choices(memtrain+memextra if mode=='balanced_memory' else train,k=4)+other.choices(front+para,k=8)+other.choices(memtrain+memextra,k=4)+other.choices(newtrain,k=4)+other.choices(reversed_train if mode=='reverse_four' else newfront,k=2)+other.choices(reversed_train if mode in ('curriculum','balanced_memory') else newfront,k=2)
   x,y=batch(rows);logits=m(x);loss=F.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1),ignore_index=-100)
   with torch.no_grad():target=teacher(x[-8:-4])
   if mode=='curriculum':pass
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  report[mode]=audit(m)
  if mode in ('curriculum','reverse_four'):torch.save(dict(state=m.state_dict(),vocab=vocab,dim=ck['dim'],context=ck['context'],parent=pin),out/f'{mode}-{seed}.pt')
 assert pin==hashlib.sha256(path.read_bytes()).hexdigest()
 print(json.dumps(report),flush=True)
