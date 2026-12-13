"""G4: independently varied destination offsets, held-out intervention families.
Independent surface-form and compositional tests; no live data or action authority."""
import torch,sys,pathlib,json,random,math,hashlib
from torch import nn
from torch.nn import functional as F
from generative_v147 import LM,words,corpus,NAMES,PLACES,OBJECTS,COLORS
from generative_v148 import data as data2
from generative_v149 import data as data3
def data():
 train,prior_comp,prior_novel,prior_mem,prior=data3()
 train=list(train); counter=[]; novel=[]; memory=[]
 for n in NAMES:
  for i,old in enumerate(PLACES):
   for j,new in enumerate(PLACES):
    if i==j: continue
    offset=(j-i)%len(PLACES)
    answer=f'{n} is now at the {new}.'
    if offset in (1,2,4):
     train.extend([(f'{n} started at the {old}. next {n} arrived at the {new}. report the latest location.',answer),
       (f'{n} was at the {old}. then {n} went to the {new}. where is {n} now?',answer),
       (f'first {n} visited the {old}. later {n} stayed at the {new}. give the current location of {n}.',answer)])
    elif offset in (5,6,7):
     counter.append((f'{n} started at the {old}. next {n} arrived at the {new}. report the latest location.',answer))
     novel.append((f'{n} left the {old} and moved to the {new}. what is the latest place?',answer))
     memory.append((f'first {n} visited the {old}. later {n} stayed at the {new}. where is {n} now?',answer))
 train=list(dict.fromkeys(train))
 seen={q for q,a in train}
 assert all(q not in seen for q,a in counter+novel+memory)
 assert len(counter)==len(novel)==len(memory)==192
 return train,counter,novel,memory,prior_comp+prior_novel+prior_mem
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);train,comp,novel,mem,prior=data()
 for seed in (14701,14702):
  torch.manual_seed(seed+150);src=next(pathlib.Path(root).rglob(f'g3-{seed}.pt'));h=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);old=ck['vocab'];vocab=old+sorted(set(w for q,a in train for w in words(q+' '+a))-set(old));ix={w:i for i,w in enumerate(vocab)}
  def enc(q):return [ix.get(w,1) for w in words(q)]
  def batch(rows):
   X=[];Y=[]
   for q,a in rows:
    pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];assert len(z)<=65
    x=z[:-1];y=[-100]*(len(pre)-1)+z[len(pre):];X.append(x+[0]*(64-len(x)));Y.append(y+[-100]*(64-len(y)))
   return torch.tensor(X),torch.tensor(Y)
  m=LM(len(vocab),ck['dim'],ck['context']);state={k:v for k,v in ck['state'].items() if k not in ('emb.weight','head.weight')};missing=m.load_state_dict(state,strict=False);assert set(missing.missing_keys)=={'emb.weight','head.weight'}
  with torch.no_grad():m.emb.weight[:len(old)].copy_(ck['state']['emb.weight'])
  def loss(x,y):return F.cross_entropy(m(x).reshape(-1,len(vocab)),y.reshape(-1),ignore_index=-100)
  @torch.no_grad()
  def gen(q):
   ids=[2]+enc(q)+[3];tokens=[]
   for _ in range(24):
    logits=m(torch.tensor([ids[-64:]]))[0,-1].clone();logits[:4]=-float('inf');k=int(logits.argmax())
    if k==4:break
    ids.append(k);tokens.append(vocab[k])
   return ' '.join(tokens)
  @torch.no_grad()
  def score(rows):
   m.eval();x,y=batch(rows);outputs=[gen(q) for q,a in rows];return dict(n=len(rows),exact=sum(a==' '.join(words(t)) for a,(_,t) in zip(outputs,rows)),loss=round(sum(float(loss(x[i:i+64],y[i:i+64])) for i in range(0,len(x),64))/math.ceil(len(x)/64),5))
  def results():return {k:score(v) for k,v in [('prior_rehearsal',prior),('heldout_offset',comp),('heldout_wording',novel),('heldout_temporal',mem)]}
  before=results();x,y=batch(train);opt=torch.optim.AdamW(m.parameters(),lr=.001)
  for _ in range(800):
   m.train();i=torch.randint(len(x),(32,));l=loss(x[i],y[i]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  after=results();samples=[dict(prompt=q,output=gen(q),expected=a) for q,a in novel[:2]+mem[:2]]+[dict(prompt=q,output=gen(q)) for q in ['hello','what is the meaning of life?','who are you?']]
  report=dict(protocol='genesis-g4-counterfactual-transfer',seed=seed,parameters=sum(v.numel() for v in m.parameters()),train=len(train),before=before,after=after,samples=samples,authority=False,caveat='Warm start with appended random vocabulary; baseline measured after vocabulary expansion. Synthetic prompt-contained facts only; prior G3 benchmark is a retention diagnostic, not independent; held-out offsets apply to G4 augmentation, not all historical data.')
  print(json.dumps(report),flush=True);(p/f'report-{seed}.json').write_text(json.dumps(report,indent=2));torch.save(dict(state=m.state_dict(),vocab=vocab,context=64,dim=64),p/f'g4-{seed}.pt');assert hashlib.sha256(src.read_bytes()).hexdigest()==h
if __name__=='__main__':main(*sys.argv[1:])
