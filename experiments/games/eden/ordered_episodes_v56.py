"""V45 learned focus retrieval in interleaved memory streams. Frozen V43 extraction and V39c storage.
Synthetic explicit reference and pronoun events, supplied roster; no open-domain claims."""
import sys,json,pathlib,torch,random,hashlib
from torch import nn
from torch.nn import functional as F
from interference_v39c import HardTrain
from roster_transfer_v44 import parse,ROSTER
from text_extraction_v43 import Extract
from text_routing_v42 import VALUES,HELD
import re,zlib
QP=['where is {e}','report {e} location','tell me where {e} is','what is the location of {e}','where can i find {e}','give me {e} location'];QI=['where is it','report its location','tell me where it is','what is its location','where can i find it','give me its location']
HP=['kindly report the location of {e}','could you tell me where {e} is'];HI=['kindly report its location','could you tell me where it is']
def qvec(q):
 x=torch.zeros(256)
 for w in re.findall('[a-z]+',q.lower()):x[zlib.crc32(w.encode())%256]+=1
 return x/max(1.,float(x.norm()))
class Query(nn.Module):
 def __init__(self):super().__init__();self.op=nn.Linear(256,2);self.entity=nn.Linear(256,4);self.time=nn.Linear(256,5)
 def forward(self,x):return self.op(x),self.entity(x),self.time(x)
@torch.no_grad()
def query(m,q):
 a,b,c=m(qvec(q)[None]);op=int(a.argmax())+1;return [op,int(b.argmax()) if op==1 else 0,int(c.argmax())]
def data(seed,n,length):
 r=random.Random(seed);x=[];y=[]
 for _ in range(n):
  focus=0;rows=[];targets=[]
  for t in range(length):
   op=r.randrange(3);e=r.randrange(4)
   if t<4:op=0;e=t
   if op==0:focus=e
   rows.append([op,e if op!=2 else 0]);targets.append(e if op==1 else focus)
  x.append(rows);y.append(targets)
 return torch.tensor(x),torch.tensor(y)
class Focus(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(7,24,batch_first=True);self.out=nn.Linear(24,4)
 def forward(self,x):return self.out(self.gru(torch.cat((F.one_hot(x[:,:,0],3),F.one_hot(x[:,:,1],4)),dim=-1).float())[0])
@torch.no_grad()
def evaluate(base,m,extract,qmodel,seed,length,fresh=False):
 x,y=data(seed,64,length);r=random.Random(seed+1);events=[];values=[];queries=[];times=[]
 for row in x.tolist():
  ev=[];val=[];qr=[];tr=[];focus=0
  for t,(op,e) in enumerate(row):
   v=r.randrange(3);val.append(v);tm=r.randrange(5);tr.append(tm)
   if op==0:
    focus=e;parsed=parse(extract,HELD[0 if t<4 else 1].format(e=ROSTER[e],v=VALUES[v]));ev.append(parsed);qr.append([0,e,0])
   else:
    ev.append([-1,-1,-1]);q=r.choice((['show the position belonging to {e}','identify where {e} can be found'] if op==1 else ['show the position belonging to it','identify where it can be found']) if fresh==2 else (['describe the whereabouts of {e}','state where {e} was recorded'] if op==1 else ['describe its whereabouts','state where it was recorded']) if fresh==3 else (['indicate the recorded position of {e}','say where {e} can be located'] if op==1 else ['indicate its recorded position','say where it can be located']) if fresh==4 else (['report the recorded whereabouts of {e}','tell me the recorded place of {e}'] if op==1 else ['report its recorded whereabouts','tell me its recorded place']) if fresh==5 else (['retrieve the stored position of {e}','where was {e} listed'] if op==1 else ['retrieve its stored position','where was it listed']) if fresh==6 else (['retrieve the location of {e}','which place holds {e}'] if op==1 else ['retrieve its location','which place holds it']) if fresh else (HP if op==1 else HI)).format(e=ROSTER[e])+(([' in the opening record',' as of now',' was its position altered',' in the preceding record',' in the record before that'] if fresh==2 else [' from the first entry',' at this moment',' did its whereabouts change',' in the entry directly before this',' in the entry two changes back'] if fresh==3 else [' in the earliest entry',' at the latest entry',' has the place changed',' just before the most recent entry',' two records before the latest'] if fresh==4 else [' in the original entry',' at the newest entry',' did the place become different',' one entry prior to the newest',' two entries prior to the newest'] if fresh==5 else [' in the initial entry',' in the current entry',' was the position changed',' at the immediately preceding entry',' two entries back from current'] if fresh==6 else [' at the start',' right now',' did it relocate',' one revision earlier',' two revisions earlier'] if fresh else [' at the beginning',' at present',' has it moved',' immediately before latest update',' two updates ago'])[tm]);qr.append(query(qmodel,q))
  events.append(ev);values.append(val);queries.append(qr);times.append(tr)
 ev=torch.tensor(events);val=torch.tensor(values);parsed=torch.tensor(queries);xx=parsed[:,:,:2].clone();time=parsed[:,:,2];goldtime=torch.tensor(times);xx[:,:,1]=torch.where(xx[:,:,0]==0,ev[:,:,0],xx[:,:,1]);pred=m(xx).argmax(-1);h=torch.zeros(len(x),4,2,16);cur=torch.full((len(x),4),-1);early=cur.clone();previous=cur.clone();second=cur.clone();archive=torch.zeros(len(x),4,3,16);idx=torch.arange(len(x));n=correct=0
 for t in range(length):
  write=ev[:,t,0]>=0;i=idx[write];e=ev[write,t,0];v=ev[write,t,1];op=ev[write,t,2]
  if len(i):
   z=torch.cat((F.one_hot(v,3).float(),(op==0).float()[:,None],(op==1).float()[:,None]),1);old=h[i,e];cand=base.cell(z[:,None,:].expand(-1,2,-1).reshape(-1,5),old.reshape(-1,16)).reshape(-1,2,16);h[i,e]=torch.where((base.gate(z)>0)[:,:,None],cand,old);archive[i,e,1]=archive[i,e,0].clone();archive[i,e,0]=old[:,1];second[i,x[write,t,1]]=previous[i,x[write,t,1]];previous[i,x[write,t,1]]=cur[i,x[write,t,1]];cur[i,x[write,t,1]]=val[write,t];
   if t<4:early[i,x[write,t,1]]=val[write,t]
  q=x[:,t,0]!=0;gt=goldtime[q,t];first=early[idx[q],y[q,t]];last=cur[idx[q],y[q,t]];g=torch.where(gt==0,first,torch.where(gt==1,last,torch.where(gt==2,3+(first!=last).long(),torch.where(gt==3,previous[idx[q],y[q,t]],second[idx[q],y[q,t]]))));read=base.read(h[idx[q],pred[q,t]]).argmax(-1);tm=time[q,t];prev=base.read(archive[idx[q],pred[q,t],0]).argmax(-1);prev2=base.read(archive[idx[q],pred[q,t],1]).argmax(-1);p=torch.where(tm==0,read[:,0],torch.where(tm==1,read[:,1],torch.where(tm==2,3+(read[:,0]!=read[:,1]).long(),torch.where(tm==3,prev,prev2))));valid=g>=0;n+=int(valid.sum());correct+=int((p[valid]==g[valid]).sum())
 return dict(turns=x.shape[0]*length,focus_correct=int((pred==y).sum()),query_parse_correct=int(((xx==x).all(-1)&(time==goldtime)&(x[:,:,0]!=0)).sum()),queries=n,correct=correct)
def main(root,extract,previous_checkpoint,out):
 global QP,QI
 QP=QP+['report the recorded whereabouts of {e}','tell me the recorded place of {e}','indicate the recorded position of {e}','say where {e} can be located','describe the whereabouts of {e}','state where {e} was recorded','find the recorded position of {e}','show the position belonging to {e}','identify where {e} can be found','state the whereabouts of {e}','retrieve the location of {e}','which place holds {e}','locate {e}','retrieve {e} location','which place is {e} in','provide the position of {e}'];QI=QI+['report its recorded whereabouts','tell me its recorded place','indicate its recorded position','say where it can be located','describe its whereabouts','state where it was recorded','find its recorded position','show the position belonging to it','identify where it can be found','state its whereabouts','which place holds it','locate it','retrieve its location','which place is it in','provide its position']
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (3701,3702):
  torch.manual_seed(seed+46);a=next(pathlib.Path(root).rglob(f'v39c-{seed}.pt'));b=next(pathlib.Path(extract).rglob(f'v43-{seed}.pt'));hashes=[hashlib.sha256(z.read_bytes()).hexdigest() for z in (a,b)];base=HardTrain();base.load_state_dict(torch.load(a,weights_only=True));base.eval();ext=Extract();ext.load_state_dict(torch.load(b,weights_only=True)['extractor']);ext.eval();src=next(pathlib.Path(previous_checkpoint).rglob(f'v55-{seed}.pt'));source_hash=hashlib.sha256(src.read_bytes()).hexdigest();ck=torch.load(src,weights_only=True);m=Focus();m.load_state_dict(ck['focus']);m.eval();qm=Query();qm.load_state_dict(ck['query']);qm.eval()
  def score():
   qm.eval();return {str(l):{'familiar':evaluate(base,m,ext,qm,seed+960000+l,l),'prior_fresh':evaluate(base,m,ext,qm,seed+960000+l,l,True),'prior_novel':evaluate(base,m,ext,qm,seed+960000+l,l,2),'prior_v53':evaluate(base,m,ext,qm,seed+960000+l,l,3),'prior_v54':evaluate(base,m,ext,qm,seed+960000+l,l,4),'prior_v55':evaluate(base,m,ext,qm,seed+960000+l,l,5),'novel':evaluate(base,m,ext,qm,seed+960000+l,l,6)} for l in (128,512)}
  before=score();qm.train();opt=torch.optim.AdamW(qm.parameters(),lr=.03);qrows=[(qvec(f.format(e=e)+' '+suffix),0,i,t) for f in QP for i,e in enumerate(ROSTER) for t,suffix in [(0,'initially'),(0,'at the beginning'),(1,'currently'),(1,'at present'),(2,'has it moved'),(2,'did it change location'),(3,'before latest update'),(3,'previous location'),(4,'two updates ago'),(4,'second previous location'),(0,'at the start of the episode'),(1,'right now currently'),(2,'did it relocate elsewhere'),(3,'one revision before now'),(4,'two revisions before now'),(0,'at the start'),(1,'right now'),(2,'did it relocate'),(3,'one revision earlier'),(4,'two revisions earlier'),(0,'opening record'),(1,'as of now'),(2,'position altered'),(3,'preceding record'),(4,'record before the preceding one'),(0,'in the opening record'),(1,'as of now'),(2,'was its position altered'),(3,'in the preceding record'),(4,'in the record before that'),(0,'first entry of record'),(1,'this moment now'),(2,'whereabouts changed'),(3,'entry directly prior'),(4,'two changes before'),(0,'from the first entry'),(1,'at this moment'),(2,'did its whereabouts change'),(3,'in the entry directly before this'),(4,'in the entry two changes back'),(0,'earliest record'),(1,'latest record now'),(2,'place changed'),(3,'before most recent record'),(4,'two records back'),(0,'in the earliest entry'),(1,'at the latest entry'),(2,'has the place changed'),(3,'just before the most recent entry'),(4,'two records before the latest'),(0,'original record'),(1,'newest record'),(2,'place became different'),(3,'one entry prior'),(4,'two entries prior'),(0,'in the original entry'),(1,'at the newest entry'),(2,'did the place become different'),(3,'one entry prior to the newest'),(4,'two entries prior to the newest'),(0,'initial record'),(1,'current record'),(2,'position changed'),(3,'immediately preceding entry'),(4,'two entries back')]]+[(qvec(f+' '+suffix),1,-100,t) for f in QI for t,suffix in [(0,'initially'),(0,'at the beginning'),(1,'currently'),(1,'at present'),(2,'has it moved'),(2,'did it change location'),(3,'before latest update'),(3,'previous location'),(4,'two updates ago'),(4,'second previous location'),(0,'at the start of the episode'),(1,'right now currently'),(2,'did it relocate elsewhere'),(3,'one revision before now'),(4,'two revisions before now'),(0,'at the start'),(1,'right now'),(2,'did it relocate'),(3,'one revision earlier'),(4,'two revisions earlier'),(0,'opening record'),(1,'as of now'),(2,'position altered'),(3,'preceding record'),(4,'record before the preceding one'),(0,'in the opening record'),(1,'as of now'),(2,'was its position altered'),(3,'in the preceding record'),(4,'in the record before that'),(0,'first entry of record'),(1,'this moment now'),(2,'whereabouts changed'),(3,'entry directly prior'),(4,'two changes before'),(0,'from the first entry'),(1,'at this moment'),(2,'did its whereabouts change'),(3,'in the entry directly before this'),(4,'in the entry two changes back'),(0,'earliest record'),(1,'latest record now'),(2,'place changed'),(3,'before most recent record'),(4,'two records back'),(0,'in the earliest entry'),(1,'at the latest entry'),(2,'has the place changed'),(3,'just before the most recent entry'),(4,'two records before the latest'),(0,'original record'),(1,'newest record'),(2,'place became different'),(3,'one entry prior'),(4,'two entries prior'),(0,'in the original entry'),(1,'at the newest entry'),(2,'did the place become different'),(3,'one entry prior to the newest'),(4,'two entries prior to the newest'),(0,'initial record'),(1,'current record'),(2,'position changed'),(3,'immediately preceding entry'),(4,'two entries back')]];qx=torch.stack([r[0] for r in qrows]);qy=torch.tensor([r[1:] for r in qrows])
  for _ in range(250):
   o,e,t=qm(qx);loss=F.cross_entropy(o,qy[:,0])+F.cross_entropy(e,qy[:,1],ignore_index=-100)+F.cross_entropy(t,qy[:,2]);opt.zero_grad();loss.backward();opt.step()
  qm.eval();scores=score();assert hashlib.sha256(src.read_bytes()).hexdigest()==source_hash;assert hashes==[hashlib.sha256(z.read_bytes()).hexdigest() for z in (a,b)]
  print(json.dumps(dict(protocol='eden-v56-temporal-composition',seed=seed,before=before,after=scores,authority=False,caveat='Learned temporal selector; explicit two-deep ordered previous-state archive of recurrent hidden vectors, endpoint comparison deterministic; known roster and cues. Queries with no previous state excluded from accuracy.')),flush=True);torch.save(dict(focus=m.state_dict(),query=qm.state_dict()),p/f'v56-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
