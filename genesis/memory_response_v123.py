"""V123: new autoregressive response head conditioned on frozen V122b memory.
Limited status vocabulary, synthetic dialogue, no external model. Original decoder untouched."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from raw_memory_v122b import Encoder,Memory,event,text_for,TEST
from contextual_memory_v121 import data
from frozen_lexical_v116 import digest
from semantic_intent_v117 import Semantic,decoder_hash
VOC=['<bos>','<eos>','the','status','is','ready','blocked','pending','complete','unknown']
def target(v):return [0,2,3,4,5+v,1]
class Response(nn.Module):
 def __init__(self):super().__init__();self.enc=nn.Linear(5,24);self.emb=nn.Embedding(len(VOC),16);self.gru=nn.GRU(16,24,batch_first=True);self.out=nn.Linear(24,len(VOC))
 def forward(self,x,prefix):
  z,_=self.gru(self.emb(prefix),self.enc(x).tanh().unsqueeze(0));return self.out(z)
@torch.no_grad()
def generate(m,x):
 p=torch.zeros(len(x),1,dtype=torch.long);out=[]
 for _ in range(5):
  n=m(x,p)[:,-1].argmax(-1);out.append(n);p=torch.cat((p,n[:,None]),1)
 return torch.stack(out,1)
def evaluate(enc,mem,dec,seed,length):
 r=random.Random(seed);x,y=data(seed,100,length);rows=[];labels=[];recognized=0;total=0
 roster=['atlas','birch','cypress','dahlia']
 for a,b in zip(x.tolist(),y.tolist()):
  events=[];gold=[]
  for (op,e,val),t in zip(a,b):
   q=text_for(r,TEST,roster,op,e,val);p=event(enc,q,roster);total+=1
   if p is not None:recognized+=1;events.append(p);gold.append(t)
   elif t!=-100:labels.append(t);rows.append(torch.zeros(5))
  if events:
   z=mem(torch.tensor([events]))[0]
   for k,t in enumerate(gold):
    if t!=-100:rows.append(z[k]);labels.append(t)
 logits=torch.stack(rows);expected=torch.tensor([target(v)[1:] for v in labels])
 out=generate(dec,logits.softmax(-1));pred=logits.argmax(-1);gold=torch.tensor(labels)
 oracle=generate(dec,F.one_hot(gold,5).float());return dict(turns=total,recognized=recognized,queries=len(labels),memory_correct=int((pred==gold).sum()),response_exact=int((out==expected).all(1).sum()),oracle_exact=int((oracle==expected).all(1).sum()),faithful_to_memory=int((out==torch.tensor([target(v)[1:] for v in pred.tolist()])).all(1).sum()))
def main(root,oldroot,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+123);src=next(pathlib.Path(root).rglob(f'v122*-{seed}.pt'));old=next(pathlib.Path(oldroot).rglob(f'v120b-{seed}.pt'));h=digest(src);oh=digest(old);ck=torch.load(src,weights_only=True);prior=torch.load(old,weights_only=True)
  enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval();frozen=Semantic();frozen.load_state_dict(prior['decoder_state']);assert decoder_hash(frozen)==ck['decoder_sha256']
  dec=Response();opt=torch.optim.AdamW(dec.parameters(),lr=.01);labels=torch.arange(5).repeat(24);y=torch.tensor([target(v) for v in labels.tolist()])
  for _ in range(220):
   z=F.one_hot(labels,5).float()*.9+.02;loss=F.cross_entropy(dec(z,y[:,:-1]).flatten(0,1),y[:,1:].flatten());opt.zero_grad();loss.backward();opt.step()
  dec.eval()
  with torch.no_grad():scores={l:evaluate(enc,mem,dec,seed+534000+l,l) for l in (48,80)}
  assert h==digest(src) and oh==digest(old) and decoder_hash(frozen)==ck['decoder_sha256']
  print(json.dumps(dict(protocol='genesis-v123-response',seed=seed,scores=scores,source_unchanged=True,decoder_unchanged=True,authority=False,caveat='Five semantic states, new learned token decoder, synthetic paraphrases and supplied roster. Not open-domain conversation.')),flush=True)
  torch.save(dict(encoder=enc.state_dict(),memory=mem.state_dict(),response=dec.state_dict(),source_sha256=h,decoder_sha256=ck['decoder_sha256']),p/f'v123-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
