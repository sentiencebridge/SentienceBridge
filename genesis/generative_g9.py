"""G9: balanced question-entity supervision from frozen G8; independent synthetic test split."""
import hashlib,json,pathlib,sys,random,torch
from torch.nn import functional as F
from generative_v147 import LM,words,NAMES,PLACES
from generative_v150 import data
def build():
 train=[]; held=[]; novel=[]; pairs=[]; fresh=[]; unseen=[]; distractor=[]
 for i,n in enumerate(NAMES):
  for j,m in enumerate(NAMES):
   if i==j:continue
   for a,p in enumerate(PLACES):
    q=PLACES[(a+1+(i+j)%7)%8]; old=PLACES[(a+3)%8]
    target=f'{n} is now at the {p}.'
    base=f'{n} was at the {old}. {m} is at the {q}. update: {n} is at the {p}.'
    prompt=f'{base} where is {n} now?'
    hold=(i+2*j+a)%7==0
    if hold:
     held.append((prompt,target))
     unseen.append((f'{m} is at the {q}. at the {old} was {n}. now {n} is at the {p}. where is {n}?',target))
     distractor.append((f'{base} where is {m} now?',f'{m} is now at the {q}.'))
     novel.append((f'{m} is at the {q}. {n} left the {old} and moved to the {p}. identify the present location of {n}.',target))
     fresh.append((f'{n} left the {old} and moved to the {p}. {m} is at the {q}. where is {n} now?',target))
     other=PLACES[(a+1)%8]
     pairs.append((prompt,target,f'{n} was at the {old}. {m} is at the {q}. update: {n} is at the {other}. where is {n} now?',f'{n} is now at the {other}.'))
    else:
     train.extend([(f'{base} where is {m} now?',f'{m} is now at the {q}.'),(f'{n} left the {old} and moved to the {p}. {m} is at the {q}. where is {n} now?',target),(f'{m} is at the {q}. now {n} is at the {p}. before that {n} was at the {old}. where is {n} now?',target),(prompt,target),(f'{m} is at the {q}. {n} was at the {old}. then {n} went to the {p}. where is {n} now?',target),(f'{n} was at the {old}. update: {n} is at the {p}. {m} is at the {q}. report the latest location of {n}.',target),(f'{m} is at the {q}. {n} left the {old} and moved to the {p}. identify the present location of {n}.',target),(f'{n} moved to the {p} after leaving the {old}. {m} is at the {q}. tell me the latest place of {n}.',target),(f'{m} is at the {q}. {n} arrived at the {p} after leaving the {old}. where is {n} now?',target)])
 assert not set(q for q,a in train)&set(q for q,a in held+novel+fresh+unseen+distractor)
 assert all(len(words(q))+len(words(a))+3<=65 for q,a in train+held+novel+fresh+unseen+distractor)
 return train,held,novel,pairs,fresh,unseen,distractor
def main(root,out):
 torch.set_num_threads(2);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 new,held,novel,pairs,fresh,unseen,distractor=build();rehearsal,*_=data()
 for seed in (14701,14702):
  torch.manual_seed(seed+900);src=next(pathlib.Path(root).rglob(f'g8-{seed}.pt'));pin=hashlib.sha256(src.read_bytes()).hexdigest()
  ck=torch.load(src,weights_only=True);v=ck['vocab'];ix={w:i for i,w in enumerate(v)}
  m=LM(len(v),ck['dim'],ck['context']);m.load_state_dict(ck['state'])
  def enc(q):return [ix.get(w,1) for w in words(q)]
  @torch.no_grad()
  def gen(q):
   ids=[2]+enc(q)+[3];out=[]
   for _ in range(24):
    logits=m(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
    if k==4:break
    ids.append(k);out.append(v[k])
   return ' '.join(out)
  def exact(q,a):return gen(q)==' '.join(words(a))
  def evaluate():
   m.eval()
   return {**{k:{'n':len(rows),'exact':sum(exact(q,a) for q,a in rows)} for k,rows in [('heldout_entities',held),('prior_wording_holdout',novel),('prior_fresh_word_order',fresh),('unseen_syntax',unseen),('distractor_query',distractor)]},'paired':{'n':len(pairs),'both_correct':sum(exact(q,a) and exact(r,b) for q,a,r,b in pairs)},'rehearsal_probe':{'n':len(rehearsal[:64]),'exact':sum(exact(q,a) for q,a in rehearsal[:64])}}
  before=evaluate();old=v[:];v=old+sorted({w for q,a in new for w in words(q+' '+a)}-set(old));ix={w:i for i,w in enumerate(v)}
  prior=m;m=LM(len(v),ck['dim'],ck['context']);state={k:t for k,t in prior.state_dict().items() if k not in ('emb.weight','head.weight')};m.load_state_dict(state,strict=False)
  with torch.no_grad():m.emb.weight[:len(old)].copy_(prior.emb.weight)
  expanded_before=evaluate()
  def batch(rows):
   X=[];Y=[]
   for q,a in rows:
    pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];assert len(z)<=65
    x=z[:-1];y=[-100]*(len(pre)-1)+z[len(pre):]
    X.append(x+[0]*(64-len(x)));Y.append(y+[-100]*(64-len(y)))
   return torch.tensor(X),torch.tensor(Y)
  x,y=batch(new);rx,ry=batch(rehearsal);oldrows=[(q,a) for q,a in new if q.startswith(a.split()[0]+' was at ') and 'update:' in q and q.endswith('where is '+a.split()[0]+' now?')];assert oldrows;otherrows=[(q,a) for q,a in new if 'update:' in q and q.endswith('where is '+a.split()[0]+' now?') and not q.startswith(a.split()[0]+' was at ')];assert len(otherrows)==len(oldrows);ox,oy=batch(oldrows);dx,dy=batch(otherrows);opt=torch.optim.AdamW(m.parameters(),lr=.00035)
  for step in range(800):
   m.train();i=torch.randint(len(x),(24,));j=torch.randint(len(rx),(8,));k=torch.randint(len(ox),(24,));xx=torch.cat([x[i],rx[j],ox[k],dx[k]]);yy=torch.cat([y[i],ry[j],oy[k],dy[k]])
   loss=F.cross_entropy(m(xx).reshape(-1,len(v)),yy.reshape(-1),ignore_index=-100)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  after=evaluate();m.eval()
  report=dict(protocol='genesis-g9-balanced-questions',seed=seed,before=before,expanded_before=expanded_before,after=after,train=len(new),unknown_tokens=sorted({w for q,a in new+held+novel+fresh+unseen+distractor for w in words(q+' '+a) if w not in ix}),samples=[dict(prompt=q,expected=a,output=gen(q)) for q,a in novel[:4]],authority=False,caveat='Equal sampling of paired question targets for the same training contexts; synthetic only. Previous evaluation split retained for comparison, not used for model selection.')
  print(json.dumps(report),flush=True);(out/f'report-{seed}.json').write_text(json.dumps(report,indent=2));torch.save(dict(state=m.state_dict(),vocab=v,context=ck['context'],dim=ck['dim']),out/f'g9-{seed}.pt')
  assert hashlib.sha256(src.read_bytes()).hexdigest()==pin
if __name__=='__main__':main(*sys.argv[1:])
