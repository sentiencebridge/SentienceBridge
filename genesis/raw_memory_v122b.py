"""V122: raw-text learned event encoder feeding frozen V121 recurrent memory.
Synthetic paraphrases and supplied entity roster. No external language model.
"""
import sys,json,random,pathlib,torch
from torch import nn
from torch.nn import functional as F
from contextual_memory_v121 import Memory,data
import copy
from contextual_dialogue_v120b import vec,Context,evaluate
from frozen_lexical_v116 import digest
from semantic_intent_v117 import Semantic,decoder_hash
import compositional_intent_v119 as v
# Normalize only explicit registered names; operation and value learned from text.
VALUES=['ready','blocked','pending','complete']
TRAIN=[['{e} is {v}','set {e} to {v}','correction {e} is {v}','update {e} status to {v}','actually {e} is {v}'],['focus on {e}','talk about {e}','switch to {e}'],['what is the status of {e}','report {e} condition','how is {e}'],['what is its status','how is it','report its condition'],['hello there','do not update {e}','tell me a joke','what is the weather']]
TEST=[['{e} is now {v}','actually set {e} to {v}','correct the status of {e} to {v}'],['switch focus to {e}','let us talk about {e}'],['report the status of {e}','what is {e} condition'],['report its status','what condition is it in'],['do not set {e} to {v}','tell me a story','never update {e}']]
ROSTER=['sable','meridian','cobalt','vesper']
FRESH=['quartz','zephyr','orion','lyra']
def normalize(q,roster):
 return ' '.join('slotname' if t in roster else t for t in q.lower().split())
class Encoder(nn.Module):
 def __init__(self):super().__init__();self.h=nn.Sequential(nn.Linear(512,80),nn.Tanh());self.op=nn.Linear(80,5);self.val=nn.Linear(80,4)
 def forward(self,x):
  h=self.h(x);return self.op(h),self.val(h)
def text_for(r,forms,roster,op,e,val):
 return r.choice(forms[op]).format(e=roster[e],v=VALUES[val])
def train_data():
 rows={}
 for op,forms in enumerate(TRAIN):
  for form in forms:
   for val in range(4):
    q=form.format(e='slotname',v=VALUES[val]);label=(op,val if op==0 else -100)
    if q in rows:assert rows[q]==label
    rows[q]=label
 return torch.stack([vec(q) for q in rows]),torch.tensor(list(rows.values()))
@torch.no_grad()
def event(m,q,roster):
 words=q.lower().split();names=[roster.index(t) for t in words if t in roster]
 if any(t in words for t in ['not','never']):return None
 o,z=m(vec(normalize(q,roster))[None]);op=int(o.argmax(-1));val=int(z.argmax(-1))
 if op==4 or (len(names)!=1 if op<3 else len(names)!=0):return None
 return (op,names[0] if names else 0,val if op==0 else 0)
def verify(m,mem,seed):
 r=random.Random(seed);x,y=data(seed,160,48);pred=[];expected=[];ops=exact=rejects=reject_ok=0;accepted_wrong=0
 # At each dialogue start explicitly establish focus; raw text contains no numeric labels.
 for a,b in zip(x.tolist(),y.tolist()):
  events=[];targets=[];gold=[];accepted_mask=[]
  for j,(op,e,val) in enumerate(a):
   q=text_for(r,TEST,FRESH,op,e,val);p=event(m,q,FRESH);ops+=1
   correct=p is not None and p[:2]==((op,0) if op==3 else (op,e)) and (op!=0 or p[2]==val)
   exact+=int(correct);accepted_wrong+=int(p is not None and not correct)
   # Rejects are not inserted into memory; scoring is against actual accepted sequence.
   if p is not None:
    events.append(p);targets.append(b[j]);accepted_mask.append(j)
   if j%7==0:
    bad=text_for(r,TEST,FRESH,4,e,val);rejects+=1;reject_ok+=int(event(m,bad,FRESH) is None)
  if events:
   z=mem(torch.tensor([events])).argmax(-1)[0].tolist();table=dict(zip(accepted_mask,z))
   pred.extend(table.get(j,-1) for j,t in enumerate(b) if t!=-100);expected.extend(t for t in b if t!=-100)
 # structured baseline on exact same test sequence (different irrelevant value inputs retained).
 z=mem(x).argmax(-1);mask=y!=-100
 return dict(events=ops,events_correct=exact,accepted_wrong=accepted_wrong,rejects=rejects,reject_correct=reject_ok,queries=len(expected),query_correct=sum(a==b for a,b in zip(pred,expected)),structured_baseline=int((z[mask]==y[mask]).sum()))
def main(root121,root120,root122,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True);x,y=train_data()
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+122);src=next(pathlib.Path(root121).rglob(f'v121-{seed}.pt'));old=next(pathlib.Path(root120).rglob(f'v120b-{seed}.pt'));before=digest(src);oldhash=digest(old)
  ck=torch.load(src,map_location='cpu',weights_only=True);base=torch.load(old,map_location='cpu',weights_only=True);mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
  d=Semantic();d.load_state_dict(base['decoder_state']);d.eval();assert decoder_hash(d)==ck['decoder_sha256']
  encsrc=next(pathlib.Path(root122).rglob(f'v122-{seed}.pt'));encbefore=digest(encsrc);enc=torch.load(encsrc,map_location='cpu',weights_only=True);m=Encoder();m.load_state_dict(enc['encoder']);m.eval();s0=verify(m,mem,seed+122000);fresh0=verify(m,mem,seed+223000)
  # New memory branch only. Train with canonicalized fields that text does not encode.
  adapted=copy.deepcopy(mem);adapted.train();opt=torch.optim.AdamW(adapted.parameters(),lr=.001)
  tx,ty=data(seed+33000,1200,32);tx[:,:,2]=torch.where(tx[:,:,0]==0,tx[:,:,2],0);tx[:,:,1]=torch.where(tx[:,:,0]==3,0,tx[:,:,1])
  for _ in range(240):
   j=torch.randint(len(tx),(32,));loss=F.cross_entropy(adapted(tx[j]).flatten(0,1),ty[j].flatten(),ignore_index=-100);opt.zero_grad();loss.backward();opt.step()
  adapted.eval();s=verify(m,adapted,seed+122000);fresh=verify(m,adapted,seed+223000);assert digest(encsrc)==encbefore;assert digest(src)==before and digest(old)==oldhash and decoder_hash(d)==ck['decoder_sha256']
  print(json.dumps(dict(protocol='genesis-v122b-raw-memory',seed=seed,stats=s,prior=s0,fresh=fresh,fresh_prior=fresh0,source_unchanged=True,decoder_unchanged=True,authority=False,caveat='Synthetic text templates and supplied four-entity roster; no general conversational generation; frozen memory receives predicted events.')),flush=True)
  torch.save(dict(seed=seed,encoder=m.state_dict(),memory=adapted.state_dict(),source_sha256=before,decoder_sha256=ck['decoder_sha256']),p/f'v122-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
