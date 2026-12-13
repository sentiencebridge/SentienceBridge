"""V138: attribute-conditioned learned value head with residual feature encoder; isolated gate recovery."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from composition_v134 import *
from semantic_selective_v137 import VA,FORMS,FRESH,CAL,CALNEG,TESTNEG,training,measure
from composition_learning_v136 import NEW,NOVEL,EXTRA,examples
from paraphrase_learning_v135 import AUG,ALIASES,UNSEEN
from support_contrast_v136b import build,other,matrix,NEG_PREFIX,NEG_OTHER
from frozen_lexical_v116 import digest
from write_isolation_v133 import Memory133
NOVEL138=[['store {v} as the recorded {a} belonging to {e}','for {e} let the {a} read {v}'],['make {e} our subject of discussion','shift the conversation toward {e}'],['report the value of {e} for {a}','which value is assigned to {e} {a}'],['report the value of its {a}','which value is assigned to its {a}']]
TRAIN138=[['save {v} as {e} {a}','write the {a} of {e} as {v}'],['discuss {e} from now on','choose {e} as our subject'],['state what {e} has for {a}','return the {a} belonging to {e}'],['state what it has for {a}','return the {a} belonging to it']]
class Factorized(nn.Module):
 def __init__(self,base):
  super().__init__();self.base=base;self.hidden=nn.Sequential(nn.Linear(512,96),nn.ReLU());self.delta=nn.Linear(96,12);self.values=nn.Linear(96,16)
  nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias);nn.init.zeros_(self.values.weight);nn.init.zeros_(self.values.bias)
 def forward(self,x):
  o,a,e,v=self.base(x);h=self.hidden(x);r=self.delta(h).reshape(-1,3,4);a=a+r[:,1];slots=self.values(h).reshape(-1,4,4)+v[:,None,:];value=(slots*a.softmax(-1)[:,:,None]).sum(1);return o+r[:,0],a,e+r[:,2],value
def samples():
 for op in range(4):
  for e in range(4):
   for a in range(4):
    for z in range(4):
     if op==0 and held(e,a,z):continue
     for f in TRAIN[op]+AUG[op]+EXTRA[op]+FORMS[op]+TRAIN138[op]:
      for al in [ATTR[a],NEW[a]]:
       for vv in [VALUES[a][z]]+([VA[a][z]] if (e+z)%2==0 else []):
        yield f.format(e=NAMES[e],a=al,v=vv),(op,a if op!=1 else -100,e if op!=3 else -100,z if op==0 else -100)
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
 x=torch.stack([feature(q) for qs in raw for q in qs]);pred=torch.stack([z.argmax(-1) for z in parser(x)],1).reshape(B,L,4);g=torch.tensor(gold);write=g[:,:,0]==0;slot_accuracy=[int(((pred[:,:,i]==g[:,:,i])&write).sum()) for i in range(4)];exact=int(((pred==g)|(g==-100)).all(-1).sum())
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



def variants(forms):
 return list(dict.fromkeys(f.format(e=e,a=al,v=vv) for fs in forms for f in fs for e in NAMES for a in range(4) for al in [ATTR[a],NEW[a]] for z in range(4) for vv in [VALUES[a][z],VA[a][z]]))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 records=list(samples());x=torch.stack([feature(q) for q,_ in records]);y=torch.tensor([r for _,r in records]);good=list(dict.fromkeys(q for q,_ in records));bad=[p+q for p in NEG_PREFIX+['cancel the request to ','stop trying to ','leave unchanged: '] for q in good]+other(NEG_OTHER+TESTNEG)
 bad+=['set '+e+' '+a+' to '+v for e in NAMES for i,a in enumerate(ATTR) for j,vs in enumerate(VALUES) if i!=j for v in vs]
 gx=matrix(good);gy=matrix(bad);caltext=variants(CAL);cx=matrix(caltext);cy=matrix(other(CALNEG)+['please refrain from '+q for q in caltext]);testtext=variants(NOVEL138);tx=matrix(testtext);ty=matrix(other(['compose a novel about {e}','discard all saved entries','what is the weight of {e}','order a meal for {e}'])+['under no circumstances '+q for q in testtext]+['please avoid '+q for q in testtext])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+138);p=next(pathlib.Path(root).rglob(f'v137-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  base=Parse();base.load_state_dict(ck['composition_parser']);base.eval();d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score(m):
   m.eval();return {name:evaluate(m,d,mem,att,seed+9380000,128,f,a,v) for name,f,a,v in [('familiar',TEST,False,False),('prior',FRESH,True,True),('novel',NOVEL138,True,False),('novel_values',NOVEL138,True,True)]}
  before=score(base);m=Factorized(base);m.train();opt=torch.optim.AdamW(m.parameters(),lr=.003)
  for _ in range(900):
   j=torch.randint(len(x),(256,));loss=sum(F.cross_entropy(z,y[j,i],ignore_index=-100) for i,z in enumerate(m(x[j])));opt.zero_grad();loss.backward();opt.step()
  after=score(m);g=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Linear(64,2));g.load_state_dict(ck['support_gate137']);g.eval();baseline=measure(g,tx,ty,ck['support_threshold137']);g.train();opt=torch.optim.AdamW(g.parameters(),lr=.0007)
  for _ in range(450):
   a=torch.randint(len(gx),(192,));b=torch.randint(len(gy),(128,));z=torch.cat((gx[a],gy[b]));target=torch.cat((torch.ones(192,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(g(z),target);opt.zero_grad();loss.backward();opt.step()
  g.eval();cal=[(t,measure(g,cx,cy,t)) for t in [.35,.5,.6,.7,.8,.9,.95,.98,.99]];threshold=min(cal,key=lambda q:(3*q[1]['false_accepted']/q[1]['invalid']+1-q[1]['accepted']/q[1]['valid'],q[0]))[0];result=measure(g,tx,ty,threshold);assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v138-factorized-values',seed=seed,before=before,after=after,gate_before=baseline,gate_after=result,threshold=threshold,authority=False,caveat='Synthetic four-attribute task; learned attribute-conditioned value head; gate evaluated separately; no open-domain claim.')),flush=True)
  torch.save(dict(ck,factorized138=m.state_dict(),support_gate138=g.state_dict(),support_threshold138=threshold),dest/f'v138-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
