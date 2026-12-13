"""V108: bounded grounded neural language generation from independent quest state.
No templates or lookup table at inference. Held-out name/state/count combinations.
The synthetic training language is narrow, not conversational intelligence.
"""
import json,itertools,torch
from torch import nn
from torch.nn import functional as F
import semantic_direction_v107 as old
NAMES=['mira','orin','luna','tari'];STATES=['unstarted','active','complete'];COUNTS=['zero','one','two','three'];QUESTIONS=['what is my quest','tell me the task','how is the quest going','report my progress','who are you','tell me your name']
def answer(name,state,count,act):
 if act==0:return ['protect','the','grove','from','undead'] if state!='complete' else ['you','protected','the','grove']
 if act==1:return ['you','defeated',count,'undead','quest',state]
 return ['i','am',name]
VOC=sorted(set(['<pad>','<bos>','<eos>']+NAMES+STATES+COUNTS+['protect','the','grove','from','undead','you','protected','defeated','quest','i','am']+' '.join(QUESTIONS).split()))
I={v:k for k,v in enumerate(VOC)};B=I['<bos>'];E=I['<eos>'];P=I['<pad>']
def encode(name,state,count,q):return [I[name],I[state],I[count]]+[I[w] for w in q.split()]+[P]*(7-len(q.split()))
def rows(held):
 for ni,n in enumerate(NAMES):
  for si,s in enumerate(STATES):
   for ci,c in enumerate(COUNTS):
    for qi,q in enumerate(QUESTIONS):
     if ((ni+si+ci+qi)%4==0)!=held:continue
     yield encode(n,s,c,q),[I[x] for x in answer(n,s,c,qi//2)]+[E],(n,s,c,q)
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(len(VOC),32,padding_idx=P);self.state=nn.Linear(32*3+32,64);self.rnn=nn.GRU(32,64,batch_first=True);self.out=nn.Linear(64,len(VOC))
 def initial(self,x):
  e=self.emb(x);return torch.tanh(self.state(torch.cat((e[:,:3].reshape(len(x),96),e[:,3:].sum(1)),1))).unsqueeze(0)
 def forward(self,x,y):
  h,_=self.rnn(self.emb(y),self.initial(x));return self.out(h)
def train(seed):
 torch.manual_seed(seed);m=Model();r=list(rows(False));x=torch.tensor([x for x,_,_ in r]);y=torch.tensor([a+[P]*(8-len(a)) for _,a,_ in r]);z=torch.cat((torch.full((len(y),1),B),y[:,:-1]),1);opt=torch.optim.AdamW(m.parameters(),lr=.012)
 for _ in range(250):
  pred=m(x,z);loss=F.cross_entropy(pred.reshape(-1,len(VOC)),y.reshape(-1),ignore_index=P);opt.zero_grad();loss.backward();opt.step()
 return m.eval()
@torch.no_grad()
def generate(m,x):
 h=m.initial(torch.tensor([x]));token=torch.tensor([[B]]);out=[]
 for _ in range(8):
  z,h=m.rnn(m.emb(token),h);token=m.out(z).argmax(-1)
  k=int(token.item())
  if k==E:return out+[E]
  out.append(k)
 return out
def main():
 torch.set_num_threads(2);old.main();ok=True
 for seed in (9701,9702,9703):
  m=train(seed);r=list(rows(True));bad=[];examples=[]
  for x,y,meta in r:
   g=generate(m,x)
   if g!=y:bad.append(dict(case=meta,want=[VOC[k] for k in y],got=[VOC[k] for k in g]))
   if len(examples)<3:examples.append(dict(case=meta,answer=' '.join(VOC[k] for k in g if k!=E)))
  acc=(len(r)-len(bad))/len(r);print(json.dumps(dict(protocol='genesis-v108-grounded-generation',seed=seed,total=len(r),exact=len(r)-len(bad),accuracy=acc,examples=examples,errors=bad[:5],authority=False,caveat='Synthetic bounded NPC language, no template lookup at inference; not unrestricted language or independent learning.')),flush=True);ok=ok and acc>=.95
 assert ok
if __name__=='__main__':main()
