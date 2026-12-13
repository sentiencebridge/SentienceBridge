"""Genesis V147-G1: independent autoregressive decoder, trained from random weights.
Original synthetic dialogue, no external model at inference; narrow domain, not consciousness."""
import torch,random,re,json,pathlib,sys,math
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(2)
NAMES=['alder','birch','cedar','willow','mira','rowan','iris','fern']
PLACES=['grove','river','hill','village','garden','forest','tower','lake']
OBJECTS=['lantern','book','stone','seed','map','flower','key','rope']
COLORS=['red','blue','green','gold','white','black','silver','purple']
def words(x):return re.findall(r"[a-z]+|[.!?,]",x.lower())
def corpus():
 train=[];test=[]
 for i,n in enumerate(NAMES):
  for j,p in enumerate(PLACES):
   for k,o in enumerate(OBJECTS):
    c=COLORS[(i+j+k)%8]
    pairs=[
    (f'{n} lives near the {p}. where does {n} live?',f'{n} lives near the {p}.'),
    (f'{n} found a {c} {o} in the {p}. what did {n} find?',f'{n} found a {c} {o}.'),
    (f'{n} carries a {o}. what is in their hands?',f'they carry a {o}.'),
    (f'{n} moved from the {PLACES[(j+1)%8]} to the {p}. where are they now?',f'they are now at the {p}.'),
    (f'i saw a {c} {o} near the {p}. can you describe it?',f'it is a {c} {o} near the {p}.'),
    (f'{n} found a {o}. then {n} gave it to {NAMES[(i+1)%8]}. who has it now?',f'{NAMES[(i+1)%8]} has the {o} now.')]
    for family,pair in enumerate(pairs):
     split=(i+2*j if family in [0,3] else i+3*k if family in [2,5] else 2*j+3*k+i)
     (test if split%7==0 else train).append(pair)
 for q,a in [('hello','hello. how are you today?'),('good morning','good morning. i hope your day goes well.'),('what can you do?','i can talk about simple stories and remember details in a short conversation.'),('who are you?','i am genesis, a small experimental language model.'),('are you conscious?','i do not know. my words do not prove consciousness.'),('do you know everything?','no. i can make mistakes and there is much i do not know.'),('goodbye','goodbye. thank you for talking with me.'),('i am sad','i am sorry to hear that. would you like to talk?'),('i am happy','i am glad to hear that. what made you happy?')]:
  train.extend([(q,a)]*40)
 # New surface forms not used in training; separate from compositional pair holdout.
 novel=[(f'{n} stayed at the {p}. tell me the place.',f'{n} lives near the {p}.') for n,p in zip(NAMES,PLACES[::-1])]
 return list(dict.fromkeys(train)),list(dict.fromkeys(test)),novel
class LM(nn.Module):
 def __init__(self,v,dim=64,ctx=64):
  super().__init__();self.ctx=ctx;self.emb=nn.Embedding(v,dim);self.pos=nn.Embedding(ctx,dim)
  self.blocks=nn.TransformerEncoder(nn.TransformerEncoderLayer(dim,4,dim*2,dropout=0,batch_first=True,norm_first=True),2,enable_nested_tensor=False)
  self.norm=nn.LayerNorm(dim);self.head=nn.Linear(dim,v,bias=False);self.head.weight=self.emb.weight
  self.register_buffer('mask',torch.triu(torch.ones(ctx,ctx,dtype=torch.bool),1),persistent=False)
 def forward(self,x):
  t=x.shape[1];h=self.emb(x)+self.pos(torch.arange(t,device=x.device));return self.head(self.norm(self.blocks(h,mask=self.mask[:t,:t])))
def main(out):
 p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);train,test,novel=corpus()
 assert not set(train)&set(test)
 vocab=['<pad>','<unk>','<user>','<assistant>','<end>']+sorted(set(w for q,a in train for w in words(q+' '+a)))
 idx={w:i for i,w in enumerate(vocab)}
 def enc(t):return [idx.get(w,1) for w in words(t)]
 def batch(rows):
  xs=[];ys=[]
  for q,a in rows:
   pre=[2]+enc(q)+[3];z=pre+enc(a)+[4];assert len(z)<=65
   x=z[:-1];y=[-100]*(len(pre)-1)+z[len(pre):]
   xs.append(x+[0]*(64-len(x)));ys.append(y+[-100]*(64-len(y)))
  return torch.tensor(xs),torch.tensor(ys)
 tx,ty=batch(train);vx,vy=batch(test);nx,ny=batch(novel)
 def loss(m,x,y):return F.cross_entropy(m(x).reshape(-1,len(vocab)),y.reshape(-1),ignore_index=-100)
 @torch.no_grad()
 def generate(m,q):
  ids=[2]+enc(q)+[3];result=[]
  for _ in range(24):
   t=int(m(torch.tensor([ids[-64:]]))[0,-1].argmax())
   if t==4:break
   result.append(vocab[t]);ids.append(t)
  return ' '.join(result)
 @torch.no_grad()
 def evaluate(m,rows,x,y):
  m.eval();n=min(128,len(rows));pred=[generate(m,q) for q,a in rows[:n]];return dict(loss=round(sum(float(loss(m,x[i:i+64],y[i:i+64])) for i in range(0,len(x),64))/math.ceil(len(x)/64),5),exact=sum(t==' '.join(words(a)) for t,(_,a) in zip(pred,rows)),generated=n)
 for seed in [14701,14702]:
  torch.manual_seed(seed);m=LM(len(vocab));opt=torch.optim.AdamW(m.parameters(),lr=.002)
  before=evaluate(m,test,vx,vy)
  for step in range(650):
   m.train();i=torch.randint(len(tx),(32,));l=loss(m,tx[i],ty[i]);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  after=evaluate(m,test,vx,vy);fresh=evaluate(m,novel,nx,ny)
  prompts=['hello','who are you?','are you conscious?','i am happy','alder found a blue lantern in the forest. what did alder find?','mira moved from the grove to the tower. where are they now?','what is the meaning of life?']
  report=dict(protocol='genesis-v147-g1-autoregressive',seed=seed,parameters=sum(x.numel() for x in m.parameters()),train=len(train),heldout=len(test),before=before,after=after,novel=fresh,samples=[dict(prompt=q,output=generate(m,q)) for q in prompts],authority=False,caveat='Synthetic narrow dialogue; exact match not comprehensive semantics; unseen vocabulary maps to unknown.')
  print(json.dumps(report),flush=True);(p/f'report-{seed}.json').write_text(json.dumps(report,indent=2));torch.save(dict(state=m.state_dict(),vocab=vocab,context=64,dim=64),p/f'g1-{seed}.pt')
if __name__=='__main__':main(sys.argv[1])
