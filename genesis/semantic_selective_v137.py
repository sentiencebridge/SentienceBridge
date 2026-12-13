"""V137: value aliases, independent composition, calibrated contrastive support. CPU only."""
import sys,json,pathlib,random,torch
from torch import nn
from torch.nn import functional as F
import composition_learning_v136 as old
from composition_v134 import *
from paraphrase_learning_v135 import AUG,UNSEEN,ALIASES,rows
from support_contrast_v136b import HOLD,HOLD_NEG,NEG_PREFIX,NEG_OTHER,build,other,matrix
from frozen_lexical_v116 import digest
from write_isolation_v133 import Memory133
VA=[['prepared','stalled','waiting','finished'],['northern','southern','eastern','western'],['minor','standard','major','critical'],['arid','damp','heated','chilled']]
FORMS=[['record the {a} for {e} as {v}','make {e} have {v} as its {a}'],['return our attention to {e}','let {e} be our focus'],['retrieve {e} and report its {a}','state the recorded {a} for {e}'],['state its recorded {a}','retrieve the {a} for the current topic']]
FRESH=[['write {v} into the {a} field for {e}','the recorded {a} of {e} should be {v}'],['our discussion concerns {e} now','turn our discussion toward {e}'],['what has been recorded as {e} {a}','which {a} value belongs to {e}'],['what has been recorded as its {a}','which {a} value belongs to it']]
def training():
 for op in range(4):
  for e in range(4):
   for a in range(4):
    for z in range(4):
     if op==0 and held(e,a,z):continue
     for f in TRAIN[op]+AUG[op]+old.EXTRA[op]+FORMS[op]:
      for al in [ATTR[a],old.NEW[a]]:
       for vv in [VALUES[a][z]]+([VA[a][z]] if (e+z)%2==0 else []):
        yield feature(f.format(e=NAMES[e],a=al,v=vv)),(op,a if op!=1 else -100,e if op!=3 else -100,z if op==0 else -100)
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
   qs.append(r.choice(forms[op]).format(e=NAMES[e],a=old.NEW[a] if alias and (e+a)%2 else ATTR[a],v=VA[a][v] if value_alias and (e+v)%2 else VALUES[a][v]))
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


# Additional distinct support families for calibration and untouched final testing.
CAL=[['store {v} in {e} {a}','change the {a} for {e} into {v}'],['switch our subject to {e}','talk about {e} next'],['give the {a} recorded for {e}','show {e} {a}'],['show its recorded {a}','give the {a} for it']]
TESTNEG=['cancel the proposed change to {e} {a}','leave {e} {a} unchanged','paint a portrait of {e}','what is the age of {e}','forget every entry','reserve a table for {e}']
CALNEG=['stop updating {e} {a}','leave the record alone','describe the history of {e}','find the cost of {e}']
@torch.no_grad()
def measure(m,x,y,t):
 a=m(x).softmax(-1)[:,1];b=m(y).softmax(-1)[:,1]
 return dict(valid=len(a),accepted=int((a>=t).sum()),invalid=len(b),false_accepted=int((b>=t).sum()))
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 data=list(old.examples())+list(training());x=torch.stack([q[0] for q in data]);y=torch.tensor([q[1] for q in data])
 good=build([TRAIN[i]+AUG[i]+old.EXTRA[i]+FORMS[i] for i in range(4)])
 neg=[p+q for p in NEG_PREFIX+['leave unchanged: ','refrain from ','cancel the request to ','do not ever ','stop trying to '] for q in good]+other(NEG_OTHER+['describe the age of {e}','draw {e}','cancel all changes','find the cost of {e}'])
 # Contradictory slot combinations and unknown entities are deliberately unsupported.
 neg+=['set '+e+' '+a+' to '+v for e in NAMES for i,a in enumerate(ATTR) for j,vs in enumerate(VALUES) if i!=j for v in vs]
 neg+=['set unknown '+a+' to '+v for i,a in enumerate(ATTR) for v in VALUES[i]]
 gx=matrix(good);gy=matrix(neg);caltext=build(CAL,True);calx=matrix(caltext);caly=matrix(other(CALNEG)+['please refrain from '+q for q in caltext])
 testtext=build(FRESH,True);tx=matrix(testtext);ty=matrix(other(TESTNEG)+['under no circumstances '+q for q in testtext]+['please avoid '+q for q in testtext])
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+137);p=next(pathlib.Path(root).rglob(f'v136b-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True)
  m=Parse();m.load_state_dict(ck['composition_parser']);d=Decode();d.load_state_dict(ck['composition_decoder']);d.eval();mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  def score():
   m.eval();return {name:evaluate(m,d,mem,att,seed+9370000,128,f,alias,va) for name,f,alias,va in [('familiar',TEST,False,False),('prior',old.NOVEL,True,False),('new',FRESH,True,False),('value_alias',FRESH,True,True)]}
  before=score();m.train();opt=torch.optim.AdamW(m.parameters(),lr=.002)
  for _ in range(750):
   j=torch.randint(len(x),(256,));loss=sum(F.cross_entropy(z,y[j,i],ignore_index=-100) for i,z in enumerate(m(x[j])));opt.zero_grad();loss.backward();opt.step()
  after=score();g=nn.Sequential(nn.Linear(512,64),nn.ReLU(),nn.Linear(64,2));g.load_state_dict(ck['support_gate136b']);g.eval();baseline=measure(g,tx,ty,.5);g.train();opt=torch.optim.AdamW(g.parameters(),lr=.001)
  for _ in range(650):
   a=torch.randint(len(gx),(128,));b=torch.randint(len(gy),(128,));z=torch.cat((gx[a],gy[b]));target=torch.cat((torch.ones(128,dtype=torch.long),torch.zeros(128,dtype=torch.long)));loss=F.cross_entropy(g(z),target);opt.zero_grad();loss.backward();opt.step()
  g.eval();candidates=[.5,.6,.7,.8,.9,.95,.98,.99];cal=[(t,measure(g,calx,caly,t)) for t in candidates];threshold=min(cal,key=lambda q:(3*q[1]['false_accepted']/q[1]['invalid']+1-q[1]['accepted']/q[1]['valid'],q[0]))[0]
  result=measure(g,tx,ty,threshold);assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v137-value-alias-calibration',seed=seed,before=before,after=after,gate_before=baseline,gate_after=result,threshold=threshold,calibration=cal,authority=False,caveat='Synthetic value synonyms; separate support classifier, not applied to conversational state. No open-domain claim.')),flush=True)
  torch.save(dict(ck,composition_parser=m.state_dict(),support_gate137=g.state_dict(),support_threshold137=threshold),dest/f'v137-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
