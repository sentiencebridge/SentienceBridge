"""V131 two independently stored attributes, withheld entity/attribute/value combinations.
Small synthetic task; frozen recurrent storage and attention. No open-domain claims."""
import sys,json,pathlib,random,re,torch
from torch import nn
from torch.nn import functional as F
from raw_memory_v122b import vec
from entity_attention_v125 import Memory,Attention,Response,context,gen,target
from frozen_lexical_v116 import digest
from write_isolation_v133 import Memory133
NAMES=['alder','hazel','larch','fir']
ATTR=['status','location','priority','condition'];VALUES=[['ready','blocked','pending','complete'],['north','south','east','west'],['low','normal','high','urgent'],['dry','wet','warm','cold']]
TRAIN=[['set {e} {a} to {v}','record {e} {a} as {v}','{e} {a} is {v}'],['focus on {e}','discuss {e}'],['report {e} {a}','what is {e} {a}','tell me {e} {a}','give me {e} {a}'],['report its {a}','what is its {a}','tell me its {a}','give me its {a}']]
TEST=[['please record {e} {a} as {v}','change {e} {a} to {v}'],['please focus on {e}','now discuss {e}'],['kindly tell me {e} {a}','can you report {e} {a}'],['kindly tell me its {a}','can you report its {a}']]
VOC=['<bos>','<eos>','the',*ATTR,'of','is',*sum(VALUES,[]),'unknown','i','remember','as',*['<copy'+str(i)+'>' for i in range(4)]]
def held(e,a,v):return (e+a+v)%4==0
def feature(q):return vec(' '.join(re.findall('[a-z0-9]+',q.lower())))
class Parse(nn.Module):
 def __init__(self):super().__init__();self.op=nn.Linear(512,4);self.attr=nn.Linear(512,4);self.entity=nn.Linear(512,4);self.value=nn.Linear(512,4)
 def forward(self,x):return self.op(x),self.attr(x),self.entity(x),self.value(x)
class Decode(nn.Module):
 def __init__(self):super().__init__();self.heads=nn.ModuleList(nn.Linear(4+4+5,len(VOC)) for _ in range(18));self.value=nn.Linear(25,len(VOC))
 def forward(self,x,p):z=x[:,:13];s=x[:,-2:].argmax(-1);a=torch.stack([h(z) for h in self.heads],1).reshape(-1,2,9,len(VOC));a=a[torch.arange(len(x)),s];v=torch.cat((x[:,4:8],x[:,8:13],(x[:,4:8,None]*x[:,8:12][:,None,:]).flatten(1)),1);a=torch.cat((a[:,:5],self.value(v)[:,None],a[:,6:]),1);return a[:,:p.shape[1]]
def ctx(e,a,v,s):return torch.cat((F.one_hot(e,4),F.one_hot(a,4),F.one_hot(v,5),F.one_hot(s,2)),1).float()
def answer(e,a,v,s):
 token=25 if v==4 else 9+4*a+v
 return [0,2,3+a,7,29+e,8,token,1,1,1] if s==0 else [0,26,27,29+e,3+a,28,token,1,1,1]
def trainrows():
 for op,forms in enumerate(TRAIN):
  for e in range(4):
   for a in range(4):
    for v in range(4):
     if op==0 and held(e,a,v):continue
     for f in forms:yield feature(f.format(e=NAMES[e],a=ATTR[a],v=VALUES[a][v])),(op,a if op!=1 else -100,e if op!=3 else -100,v if op==0 else -100)
@torch.no_grad()
def generate(m,x):
 p=torch.zeros(len(x),1,dtype=torch.long)
 for _ in range(9):p=torch.cat((p,m(x,p)[:,-1].argmax(-1)[:,None]),1)
 return p[:,1:]
@torch.no_grad()
def evaluate(parser,dec,mem,att,seed,length=128):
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
   qs.append(r.choice(TEST[op]).format(e=NAMES[e],a=ATTR[a],v=VALUES[a][v]))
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
 out=generate(dec,ctx(*torch.tensor(rows).T));correct=(out==torch.tensor([answer(*q)[1:] for q in targets])).all(-1)
 for q,ok in zip(targets,correct.tolist()):
  if q[2]<4 and held(*q[:3]):held_count+=1;held_ok+=ok
 return dict(turns=B*L,event_exact=exact,queries=query_count,answered=len(rows),false_answers=false_answers,exact=int(correct.sum()),heldout_answered=held_count,heldout_exact=held_ok)
def main(root,out):
 torch.set_num_threads(2);dest=pathlib.Path(out);dest.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+134);p=next(pathlib.Path(root).rglob(f'v133-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True);mem=Memory133();mem.load_state_dict(ck['memory133']);mem.eval();att=Attention();att.load_state_dict(ck['attention133']);att.eval()
  m=Parse();opt=torch.optim.AdamW(m.parameters(),lr=.03);rows=list(trainrows());x=torch.stack([r[0] for r in rows]);y=torch.tensor([r[1] for r in rows])
  for _ in range(350):
   loss=sum(F.cross_entropy(z,y[:,i],ignore_index=-100) for i,z in enumerate(m(x)));opt.zero_grad();loss.backward();opt.step()
  d=Decode();opt=torch.optim.AdamW(d.parameters(),lr=.01);rows=[(e,a,v,s) for e in range(4) for a in range(4) for v in range(5) for s in range(2) if v==4 or not held(e,a,v)];x=ctx(*torch.tensor(rows).T);y=torch.tensor([answer(*q) for q in rows])
  for _ in range(500):
   loss=F.cross_entropy(d(x,y[:,:-1]).flatten(0,1),y[:,1:].flatten());opt.zero_grad();loss.backward();opt.step()
  m.eval();d.eval();scores={l:evaluate(m,d,mem,att,seed+6340000+l,l) for l in (128,256)};assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v134-four-attribute',seed=seed,scores=scores,authority=False,caveat='Four supplied attribute types and four entities; withheld update and decoder combinations, position-factorized neural decoder rather than autoregressive GRU, synthetic templates, no open-domain language claim.')),flush=True)
  torch.save(dict(ck,composition_parser=m.state_dict(),composition_decoder=d.state_dict(),composition_vocab=VOC),dest/f'v134-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
