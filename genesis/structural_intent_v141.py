"""V141: learned operation residual over delexicalized structural features. Known slot lexicon; not open-domain parsing."""
import sys,json,pathlib,re,random,torch
from torch import nn
from torch.nn import functional as F
from composition_v134 import *
from semantic_selective_v137 import VA,FRESH
from composition_learning_v136 import NEW
from factorized_values_v138 import samples,NOVEL138
from isolated_values_v138b import ValueOnly
from isolated_intent_v139 import IntentOnly,TEST139,TRAIN139
from rehearsal_intent_v140 import IntentOnly140,TEST140,TRAIN140
from write_isolation_v133 import Memory133
from frozen_lexical_v116 import digest
TRAIN141=[['file {v} for {e} as {a}','make the {a} entry for {e} read {v}'],['switch the topic of discussion to {e}','direct the discussion to {e}'],['read the saved {a} of {e}','report what is stored for {e} {a}'],['read its saved {a}','report what is stored for its {a}']]
TEST141=[['under {a} for {e} put {v}','let {v} be the recorded {a} of {e}'],['as our next topic consider {e}','the subject to consider next is {e}'],['for {e} which {a} was saved','read back the {a} assigned to {e}'],['for it which {a} was saved','read back the {a} assigned to it']]
LEX={**{x:'entityslot' for x in NAMES},**{x:'attributeslot' for x in list(ATTR)+list(NEW)},**{x:'valueslot' for vs in list(VALUES)+list(VA) for x in vs}}
def structure(q):
 return feature(' '.join(LEX.get(w,w) for w in re.findall('[a-z0-9]+',q.lower())))
class Structural(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.base.requires_grad_(False);self.h=nn.Sequential(nn.Linear(512,96),nn.ReLU(),nn.Linear(96,4));nn.init.zeros_(self.h[-1].weight);nn.init.zeros_(self.h[-1].bias)
 def forward(self,x,s):
  o,a,e,v=self.base(x);return o+self.h(s),a,e,v
class Baseline(nn.Module):
 def __init__(self,base):super().__init__();self.base=base
 def forward(self,x,s):return self.base(x)
@torch.no_grad()
def evaluate(parser,dec,mem,att,seed,length=128,forms=None,alias=False,value_alias=False):
 r=random.Random(seed);B=24;L=length;raw=[];gold=[];questions=[]
 for b in range(B):
  focus=0;state=[[4]*4 for _ in range(4)];row=[];truth=[];qs=[]
  for t in range(L):
   op=r.randrange(4);e=r.randrange(4);a=r.randrange(4);v=r.randrange(4)
   if t<16:op=0;e=t%4;a=t//4
   if op==0:state[a][e]=v;focus=e
   if op==1:focus=e
   ref=e if op==2 else focus
   row.append((op,a if op!=1 else -100,e if op!=3 else -100,v if op==0 else -100))
   truth.append((ref,a,state[a][ref],op-2) if op>=2 else None)
   qs.append(r.choice(forms[op]).format(e=NAMES[e],a=NEW[a] if alias and (e+a)%2 else ATTR[a],v=VA[a][v] if value_alias and (e+v)%2 else VALUES[a][v]))
  raw.append(qs);gold.append(row);questions.append(truth)
 x=torch.stack([feature(q) for qs in raw for q in qs]);pred=torch.stack([z.argmax(-1) for z in parser(x,torch.stack([structure(q) for qs in raw for q in qs]))],1).reshape(B,L,4);g=torch.tensor(gold);write=g[:,:,0]==0;slot_accuracy=[int(((pred[:,:,i]==g[:,:,i])&write).sum()) for i in range(4)];exact=int(((pred==g)|(g==-100)).all(-1).sum())
 # Each bank receives focus changes for every update; only its own attribute writes values.
 banks=[]
 for a in range(4):
  op,at,e,v=pred.unbind(-1);bankop=torch.where((op==0)&(at!=a),1,op);banks.append(torch.stack((bankop,torch.where(op==3,0,e),torch.where(bankop==0,v,0)),dim=-1))
 refs=att(banks[0]).argmax(-1);vals=torch.stack([mem(z).argmax(-1) for z in banks],-1)
 rows=[];targets=[];query_count=0;false_answers=0;held_count=0;held_ok=0
 for b in range(B):
  for t in range(L):
   q=questions[b][t];op,a,e,v=pred[b,t].tolist()
   if q is not None:query_count+=1
   if op<2:continue
   if q is None:false_answers+=1;continue
   rows.append((int(refs[b,t]),a,int(vals[b,t,a]),op-2));targets.append(q)
 correct=(generate(dec,ctx(*torch.tensor(rows).T))==torch.tensor([answer(*q)[1:] for q in targets])).all(-1) if rows else torch.zeros(0,dtype=torch.bool)
 for q,ok in zip(targets,correct.tolist()):
  if q[2]<4 and held(*q[:3]):held_count+=1;held_ok+=ok
 return dict(turns=B*L,write_count=int(write.sum()),write_slots=slot_accuracy,event_exact=exact,queries=query_count,answered=len(rows),false_answers=false_answers,exact=int(correct.sum()),heldout_answered=held_count,heldout_exact=held_ok)




def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 rows=[(q,r[0]) for q,r in samples()]
 for op,forms in enumerate([a+b+c+d+e+f for a,b,c,d,e,f in zip(TRAIN139,TEST139,TRAIN140,TEST140,TRAIN141,NOVEL138)]):
  for f in forms:
   for e in NAMES:
    for a in range(4):
     for v in range(4):
      for al in [ATTR[a],NEW[a]]:
       for vv in [VALUES[a][v],VA[a][v]]:rows.append((f.format(e=e,a=al,v=vv),op))
 rows=list(dict.fromkeys(rows));x=torch.stack([feature(q) for q,_ in rows]);s=torch.stack([structure(q) for q,_ in rows]);y=torch.tensor([r for _,r in rows])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+141);p=next(pathlib.Path(root).rglob(f'v140-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=IntentOnly140(IntentOnly(ValueOnly(Parse())));base.load_state_dict(ck['intent_only140']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {name:evaluate(m,d,mem,att,seed+9410000,128,f,a,v) for name,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('prior139',TEST139,True,True),('prior140',TEST140,True,True),('novel',TEST141,True,True)]}
  before=score(Baseline(base));m=Structural(base);opt=torch.optim.AdamW(m.h.parameters(),lr=.001)
  for _ in range(700):
   j=torch.randint(len(x),(256,));logits=m(x[j],s[j])[0];loss=F.cross_entropy(logits,y[j])+.01*(m.h(s[j])**2).mean();opt.zero_grad();loss.backward();opt.step()
  after=score(m);assert digest(p)==h and all(torch.equal(t,ck['intent_only140'][k]) for k,t in base.state_dict().items())
  print(json.dumps(dict(protocol='genesis-v141-delexicalized-structure',seed=seed,before=before,after=after,gate='unchanged_v137',authority=False,known_slot_lexicon=True)),flush=True);torch.save(dict(ck,structure141=m.state_dict()),dest/f'v141-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
