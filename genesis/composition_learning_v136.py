"""V136: lexical-composition holdout, separate learned support rejection diagnostic."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
from composition_v134 import *
from paraphrase_learning_v135 import AUG,UNSEEN,ALIASES,rows
from paraphrase_diagnostic_v134b import FRESH
NEW=['stage','place','rank','health']
NOVEL=[['enter {v} for the {a} of {e}','set the {a} belonging to {e} at {v}'],['make {e} the current subject','our topic should be {e}'],['give me the recorded {a} for {e}','can you retrieve the {a} of {e}'],['give me its recorded {a}','can you retrieve its {a}']]
EXTRA=[['assign {e} {a} the value {v}','update the {a} of {e} to {v}','put {v} into {e} {a}','enter {e} {a} as {v}'],['switch attention to {e}','let us talk about {e}','make {e} our topic'],['what is the {a} of {e}','provide {e} {a}','retrieve {e} {a}'],['what is the current value of its {a}','provide its {a}','retrieve its {a}']]
BADTRAIN=['do not set {e} {a} to {v}','never change {e} {a}','tell a story about {e}','what is the weather in {e}','erase all memory','buy {e} now','ignore the {a} of {e}']
BADTEST=['please never record {e} {a} as {v}','do not update the {a} of {e}','write a poem about {e}','what is {e} made of','delete the conversation','sell {e} today']
@torch.no_grad()
def evaluate(parser,dec,mem,att,seed,length=128,forms=None,alias=False):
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
   qs.append(r.choice(forms[op]).format(e=NAMES[e],a=NEW[a] if alias and (e+a)%2 else ATTR[a],v=VALUES[a][v]))
  raw.append(qs);gold.append(row);questions.append(truth)
 x=torch.stack([feature(q) for qs in raw for q in qs]);pred=torch.stack([z.argmax(-1) for z in parser(x)],1).reshape(B,L,4);g=torch.tensor(gold);exact=int(((pred==g)|(g==-100)).all(-1).sum())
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
 return dict(turns=B*L,event_exact=exact,queries=query_count,answered=len(rows),false_answers=false_answers,exact=int(correct.sum()),heldout_answered=held_count,heldout_exact=held_ok)

def examples():
 for op,forms in enumerate(EXTRA):
  for e in range(4):
   for a in range(4):
    for z in range(4):
     if op==0 and held(e,a,z):continue
     for f in forms+TRAIN[op]+AUG[op]:
      for al in ALIASES[ATTR[a]]+([NEW[a]] if (e+a)%2==0 or op==3 else []):
       yield feature(f.format(e=NAMES[e],a=al,v=VALUES[a][z])),(op,a if op!=1 else -100,e if op!=3 else -100,z if op==0 else -100)
def negatives(forms):
 return torch.stack([feature(f.format(e=e,a=a,v=VALUES[i][j])) for f in forms for e in NAMES for i,a in enumerate(ATTR) for j in range(4)])
@torch.no_grad()
def gate_report(g,valid,bad):
 p=g(valid).argmax(-1);n=g(bad).argmax(-1)
 return dict(valid=len(p),accepted=int((p==1).sum()),invalid=len(n),false_accepted=int((n==1).sum()))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+136);p=next(pathlib.Path(root).rglob(f'v135-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  m=Parse();m.load_state_dict(ck['composition_parser']);d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score():
   m.eval();return {name:evaluate(m,d,mem,att,seed+8360000,128,f,alias) for name,f,alias in [('familiar',TEST,False),('prior_unseen',UNSEEN,False),('novel',NOVEL,False),('alias_composition',NOVEL,True)]}
  before=score();m.train();data=list(rows())+list(examples());x=torch.stack([q[0] for q in data]);y=torch.tensor([q[1] for q in data]);opt=torch.optim.AdamW(m.parameters(),lr=.003)
  for _ in range(650):
   j=torch.randint(len(x),(256,));loss=sum(F.cross_entropy(z,y[j,i],ignore_index=-100) for i,z in enumerate(m(x[j])));opt.zero_grad();loss.backward();opt.step()
  after=score();g=nn.Linear(512,2);opt=torch.optim.AdamW(g.parameters(),lr=.01);bad=negatives(BADTRAIN)
  for _ in range(300):
   j=torch.randint(len(x),(128,));k=torch.randint(len(bad),(128,));z=torch.cat([x[j],bad[k]]);target=torch.cat([torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)]);loss=F.cross_entropy(g(z),target);opt.zero_grad();loss.backward();opt.step()
  valid=torch.stack([feature(f.format(e=e,a=NEW[i],v=VALUES[i][j])) for forms in NOVEL for f in forms for e in NAMES for i in range(4) for j in range(4)])
  g.eval();guard=gate_report(g,valid,negatives(BADTEST));assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v136-composition',seed=seed,before=before,after=after,gate=guard,authority=False,caveat='Gate separately evaluated, not applied to state; new alias/entity combinations withheld from V136 explicit training; synthetic domain.')),flush=True)
  torch.save(dict(ck,composition_parser=m.state_dict(),support_gate136=g.state_dict()),dest/f'v136-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
