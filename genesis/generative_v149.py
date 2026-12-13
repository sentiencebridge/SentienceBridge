"""G2: warm-start generative model, varied language and in-prompt memory updates.
Independent surface-form and compositional tests; no live data or action authority."""
import torch,sys,pathlib,json,random,math,hashlib
from torch import nn
from torch.nn import functional as F
from generative_v147 import LM,words,corpus,NAMES,PLACES,OBJECTS,COLORS
from generative_v148 import data as data2
def data():
 old_train,old_comp,old_novel,old_mem,old_test=data2();train=old_train+old_comp+old_novel+old_mem;composition=[];novel=[];memory=[]
 for i,n in enumerate(NAMES):
  for j,p in enumerate(PLACES):
   other=PLACES[(j+3)%8];o=OBJECTS[(i+j)%8];c=COLORS[(i+2*j)%8];who=NAMES[(i+1)%8]
   samples=[]
   for fact in [f'{n} was at the {p}.',f'at the {p} we saw {n}.',f'{n} stayed beside the {p}.',f'the {p} was the home of {n}.']:
    for question in [f'where was {n}?',f'tell me the place for {n}.',f'which place did {n} visit?']:
     samples.append((fact+' '+question,f'{n} is at the {p}.'))
   for fact in [f'{n} was at the {p}. then {n} went to the {other}.',f'first {n} visited the {p}. later {n} stayed at the {other}.',f'{n} left the {p} and moved to the {other}.']:
    for question in [f'where is {n} now?',f'give the current location of {n}.',f'what is the latest place?']:
     samples.append((fact+' '+question,f'{n} is now at the {other}.'))
   for k,row in enumerate(samples):
    (composition if (i+2*j+k)%7==0 else train).append(row)
   novel.append((f'the last place we saw {n} was the {p}. identify their location.',f'{n} is at the {p}.'))
   memory.append((f'{n} started at the {p}. next {n} arrived at the {other}. report the latest location.',f'{n} is now at the {other}.'))
 train=list(dict.fromkeys(train));composition=[r for r in dict.fromkeys(composition) if r not in set(train)]
 # Train on explicit uncertainty examples, never use output as proof of knowledge or experience.
 unknown_train=[('who invented the moon?','i do not know enough to answer that.'),('what is the price of the sun?','i do not know enough to answer that.'),('explain every question in the world.','i do not know enough to answer that.')]
 train+=unknown_train
 assert not set(train)&set(composition+novel+memory)
 return train,composition,novel,memory,old_test
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);train,comp,novel,mem,prior=data()
 for seed in (14701,14702):
  torch.manual_seed(seed+149);src=next(pathlib.Path(root).rglob(f'g2-{seed}.pt'));h=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);old=ck['vocab'];vocab=old+sorted(set(w for q,a in train for w in words(q+' '+a))-set(old));ix={w:i for i,w in enumerate(vocab)}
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
  def results():return {k:score(v) for k,v in [('prior_rehearsal',prior),('composition',comp),('novel_wording',novel),('memory_updates',mem)]}
  before=results();x,y=batch(train);opt=torch.optim.AdamW(m.parameters(),lr=.001)
  for _ in range(1000):
   m.train();i=torch.randint(len(x),(32,));l=loss(x[i],y[i]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  after=results();samples=[dict(prompt=q,output=gen(q),expected=a) for q,a in novel[:2]+mem[:2]]+[dict(prompt=q,output=gen(q)) for q in ['hello','what is the meaning of life?','who are you?']]
  report=dict(protocol='genesis-g3-paraphrase-transfer',seed=seed,parameters=sum(v.numel() for v in m.parameters()),train=len(train),before=before,after=after,samples=samples,authority=False,caveat='Warm start with appended random vocabulary; baseline measured after vocabulary expansion. Synthetic prompt-contained facts only; prior rehearsal is not independent.')
  print(json.dumps(report),flush=True);(p/f'report-{seed}.json').write_text(json.dumps(report,indent=2));torch.save(dict(state=m.state_dict(),vocab=vocab,context=64,dim=64),p/f'g3-{seed}.pt');assert hashlib.sha256(src.read_bytes()).hexdigest()==h
if __name__=='__main__':main(*sys.argv[1:])
