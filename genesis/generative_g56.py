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
for seed in (14701,14702):
 src=next(root.rglob(f'contrastive_replay-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)};ctx=ck['context']
 def ok(r):return all(w in ix for w in words(' '.join(r))) and len(words(' '.join(r)))+3<=ctx
 old,held,novel=corpus();old=[r for r in old if ok(r)];retain=[r for r in held+novel if ok(r)];train=[r for r in examples(False) if ok(r)];test=[r for r in examples(True) if ok(r)];assert train and test and old and retain and not set(train)&set(test);assert all(len(words(q))>30 for q,_ in train)
 random.Random(56001).shuffle(test);test=test[:128];random.Random(43002).shuffle(retain);retain=retain[:96]
 def make():
  m=LM(len(v),ck['dim'],ctx);m.load_state_dict(ck['state']);return m
 def enc(q):return [ix[w] for w in words(q)]
 def batch(rs):
  x=[];y=[]
  for q,a in rs:
   pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];x.append(z[:-1]+[0]*(ctx-len(z)+1));y.append([-100]*(len(pre)-1)+z[len(pre):]+[-100]*(ctx-len(z)+1))
  return torch.tensor(x),torch.tensor(y)
 @torch.no_grad()
 def eval(m,rs):
  m.eval();exact=0
  for q,a in rs:
   p=[2]+enc(q)+[3];pred=[]
   for _ in range(16):
    z=m(torch.tensor([p[-ctx:]]))[0,-1].clone();z[:4]=-float('inf');k=int(z.argmax());pred.append(k)
    if k==4:break
    p.append(k)
   exact+=pred==enc(a)+[4]
  return dict(exact=exact,n=len(rs))
 def audit(m):return dict(two_update=eval(m,test),retention=eval(m,retain))
 report=dict(protocol='genesis-g56-counterfactual',seed=seed,parent=pin,train_n=len(train),updates=200,baseline=audit(make()),scope='synthetic held unordered entity pairs, repeated updates of one or both subjects, held pairs, matched varied syntax control versus training-only paired counterfactual final writes; same replay draws; direct autoregressive answers; no canonicalizer or Eden; not unrestricted language')
 for mode in ('varied_updates','counterfactual_updates'):
  torch.manual_seed(seed+4600);m=make();opt=torch.optim.AdamW(m.parameters(),lr=.0005);rr=random.Random(seed+4300);other=random.Random(seed+4601);m.train()
  for _ in range(200):
   if True:
    # Adjacent examples query different entities in the same history.
    ids=other.choices(range(len(train)//2),k=8);new=[train[2*i+j] for i in ids for j in (0,1)]
    if False:
     import re
     new=[(re.sub(r'(\w+) is now at the (\w+)\.',r'now at the \2 is \1.',q) if (j//2+_)%2 else q,a) for j,(q,a) in enumerate(new)]
   if mode in ('varied_updates','counterfactual_updates'):
    import re
    new=[(re.sub(r'(\w+) is now at the (\w+)\.',r'now at the \2 is \1.',q,count=1) if (j//2+_)%2 else q,a) for j,(q,a) in enumerate(new)]
    assert all(ok(r) for r in new)
   if mode in ('varied_updates','counterfactual_updates'):
    # Vary all remaining subject-first updates on alternating paired histories.
    new=[(re.sub(r'(\w+) is now at the (\w+)\.',r'now at the \2 is \1.',q) if (j//2+_)%2==0 else q,a) for j,(q,a) in enumerate(new)]
    assert all(ok(r) for r in new)
   if mode=='counterfactual_updates':
    # Replace half the paired histories with training-only interventions on the final write.
    for j in range(0,len(new),2):
     if (j//2+_)%2:continue
     subject=new[j][1].split()[0]
     pattern=rf'\b{re.escape(subject)} is now at the (\w+)\.|now at the (\w+) is {re.escape(subject)}\.'
     history=new[j][0].split(' where is ')[0]
     matches=list(re.finditer(pattern,history))
     assert matches
     hit=matches[-1];place=hit[1] or hit[2];alt=PLACES[(PLACES.index(place)+1+(_%7))%8]
     clause=hit[0].replace('the '+place,'the '+alt)
     for k in (j,j+1):
      q,a=new[k];q=q[:hit.start()]+clause+q[hit.end():]
      if k==j:a=a.replace('the '+place,'the '+alt)
      new[k]=(q,a)
    assert all(ok(r) for r in new)
   rows=rr.choices(old,k=16)+new
   if False:
    # Choose complete paired histories by model loss, from an independent training-only pool.
    with torch.no_grad():
     cx,cy=batch(new);losses=F.cross_entropy(m(cx).transpose(1,2),cy,ignore_index=-100,reduction='none').sum(1).reshape(-1,2).mean(1)
     hard=losses.argsort(descending=True)[:4].tolist()
    rows=rows[:16]+[new[2*i+j] for i in hard for j in (0,1)]+new[:8]
   x,y=batch(rows);pred=m(x);weights=torch.ones_like(y,dtype=torch.float);place_ids=torch.tensor([ix[w] for w in PLACES if w in ix]);weights=weights+torch.isin(y,place_ids).float() if mode in ('varied_updates','counterfactual_updates') else weights;losses=F.cross_entropy(pred.transpose(1,2),y,ignore_index=-100,reduction='none');loss=(losses*weights).sum()/(weights*y.ne(-100)).sum();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  report[mode]=audit(m);torch.save(dict(state=m.state_dict(),vocab=v,dim=ck['dim'],context=ctx,parent=pin),out/f'{mode}-{seed}.pt')
 print(json.dumps(report),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(report));assert pin==hashlib.sha256(src.read_bytes()).hexdigest()