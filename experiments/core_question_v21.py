"""V21: bounded synthetic text-to-relational-answer transfer; no external LLM."""
import hashlib
import itertools
import json
import re
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

TRAIN=(
 ("how many distinct locations are occupied","how many different places do they occupy",
  "count the locations they occupy","what is the number of different locations",
  "tell me how many places they share or occupy"),
 ("are all entities in the same location","do they all share one place",
  "is everyone in one location","tell me whether they occupy the same place",
  "are all of them at one location"),
)
HELD=(
 ("how many locations do they occupy","what is the number of distinct places",
  "count the different places they occupy","tell me the number of locations they occupy"),
 ("do all entities share the same place","are they all in one place",
  "tell me whether everyone is in the same location","is everyone at one place"),
)
def tokens(q):return re.findall(r"[a-z]+",q.lower())
def vocabulary():
 return {w:i+2 for i,w in enumerate(sorted({w for group in TRAIN for q in group for w in tokens(q)}))}
class TextDecoder(nn.Module):
 def __init__(self,n_input,n_output):
  super().__init__()
  self.qemb=nn.Embedding(n_input,12,padding_idx=0)
  self.qgru=nn.GRU(12,16,batch_first=True)
  self.init=nn.Linear(48,24)
  self.emb=nn.Embedding(n_output,12)
  self.cell=nn.GRU(12,24,batch_first=True)
  self.out=nn.Linear(24,n_output)
 def forward(self,r,q,length,t):
  z,_=self.qgru(self.qemb(q))
  state=z[torch.arange(len(q)),length-1]
  h=self.init(torch.cat((r,state),1)).tanh()[None]
  z,_=self.cell(self.emb(t),h)
  return self.out(z)

def question_probe(encoder,train_set,build,target,answer_vocab,output_path):
 qv=vocabulary()
 assert not ({q for g in TRAIN for q in g}&{q for g in HELD for q in g})
 assert all(w in qv for g in HELD for q in g for w in tokens(q))
 def encode(qs):
  ids=[[qv.get(w,1) for w in tokens(q)] for q in qs]
  lengths=torch.tensor([len(a) for a in ids])
  assert lengths.min()>0
  width=int(lengths.max())
  return torch.tensor([a+[0]*(width-len(a)) for a in ids]),lengths
 @torch.no_grad()
 def fixtures(scene,groups):
  x,y=scene;r=encoder.representation(x)
  q=[s for group in groups for s in group for _ in y]
  intents=torch.tensor([i for i,group in enumerate(groups) for _ in group for _ in y])
  truth=target(y.repeat(sum(map(len,groups))),intents)
  text,length=encode(q)
  return r.repeat(sum(map(len,groups)),1),text,length,truth,intents
 @torch.no_grad()
 def generate(m,r,q,length):
  t=torch.zeros((len(r),1),dtype=torch.long)
  for _ in range(6):t=torch.cat((t,m(r,q,length,t)[:,-1].argmax(1,keepdim=True)),1)
  return t[:,1:]
 train=fixtures(train_set,TRAIN)
 evals={}
 for n in (4,6,7):
  scene=build(n,(12,13,14,15),1,1472100+n,balanced=True)
  evals[n]={name:fixtures(scene,forms) for name,forms in (("seen",TRAIN),("held",HELD))}
 protocol={"train":TRAIN,"held":HELD,"scene_seeds":[1472104,1472106,1472107],"train_seed":1472101,"eval_seed":1472102,"steps":240,"batch":96,"answer_vocab":answer_vocab,"input_vocab":qv}
 digest=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
 for seed in (1472101,1472102):
  torch.manual_seed(seed)
  m=TextDecoder(len(qv)+2,len(answer_vocab));opt=torch.optim.Adam(m.parameters(),lr=.01)
  r,q,l,y,_=train
  for step in range(240):
   ix=torch.randint(len(y),(96,))
   truth=y[ix];inp=torch.cat((torch.zeros((len(ix),1),dtype=torch.long),truth[:,:-1]),1)
   opt.zero_grad();loss=F.cross_entropy(m(r[ix],q[ix],l[ix],inp).reshape(-1,len(answer_vocab)),truth.flatten());loss.backward();opt.step()
  m.eval()
  with torch.no_grad():
   for n,splits in evals.items():
    for split,(r,q,l,y,intent) in splits.items():
     pred=generate(m,r,q,l);exact=(pred==y).all(1)
     # Remove all lexical information: inference ablation, not trained control.
     blind=generate(m,r,torch.zeros_like(q),torch.ones_like(l))
     nscene=len(y)//(len(TRAIN[0])*2 if split=="seen" else len(HELD[0])*2)
     half=len(y)//2
     same_scene=(pred[:half].reshape(-1,nscene,6)!=pred[half:].reshape(-1,nscene,6)).any(2)
     print("CORE_V21_TEXT "+json.dumps(dict(seed=seed,entities=n,split=split,exact=int(exact.sum()),n=len(y),count_exact=int(exact[intent==0].sum()),same_exact=int(exact[intent==1].sum()),masked_exact=int((blind==y).all(1).sum()),changed_answer=int(same_scene.sum()),changed_n=same_scene.numel(),benchmark_sha256=digest)),flush=True)
  # Separate experimental checkpoint; original relation checkpoint untouched.
  dest=Path(output_path).parent/f"question-v21-{seed}.pt"
  torch.save({"encoder":encoder.state_dict(),"decoder":m.state_dict(),"question_vocab":qv,"answer_vocab":answer_vocab,"protocol_sha256":digest},dest)
