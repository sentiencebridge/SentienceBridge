"""V126: learn additional status synonyms and confidence-based rejection.
Separate encoder; V125 attention, memory and decoder retained."""
import sys,json,pathlib,random,torch,re
from torch.nn import functional as F
from raw_memory_v122b import Encoder,vec,TRAIN,VALUES
from entity_attention_v125 import Attention,Response,Memory,context,gen,target
from unfamiliar_wording_v125b import EXTRA,HOLDOUT
from contextual_memory_v121 import data
from frozen_lexical_v116 import digest
NAMES=['alder','hazel','larch','fir']
SYN=[['ready','prepared','available'],['blocked','stalled','obstructed'],['pending','waiting','awaiting'],['complete','finished','done']]
FORMS=[['mark {e} as {v}','{e} is {v}','change {e} to {v}'],['focus on {e}','switch to {e}'],['report {e} status','how is {e}'],['how is it','report its status'],['tell me a story','what is the weather','compare {e} and fir']]
FRESH=[['record {e} as {v}','{e} has become {v}'],['shift focus to {e}','let us discuss {e}'],['give me {e} status','what condition is {e} in'],['give me its status','what is its condition'],['tell me a joke','what time is it','never update {e}']]
def parse(m,q):
 ts=re.findall('[a-z0-9]+',q.lower());es=[NAMES.index(w) for w in ts if w in NAMES]
 if any(w in ts for w in ['not','never','cannot','don']):return None
 o,v=m(vec(' '.join('slotname' if w in NAMES else w for w in ts))[None]);op=int(o.argmax(-1));value=int(v.argmax(-1))
 if op==4 or (len(es)!=1 if op<3 else len(es)!=0) or float(o.softmax(-1).max())<.65:return None
 if op==0 and (float(v.softmax(-1).max())<.7 or not any(w in ts for w in SYN[value])):return None
 return (op,es[0] if es else 0,value if op==0 else 0)
def trainrows():
 for op,forms in enumerate([TRAIN[i]+EXTRA[i]+FORMS[i] for i in range(5)]):
  for f in forms:
   for v in range(4):
    for word in SYN[v][:2]:
     yield f.format(e='slotname',v=word),op,v if op==0 else -100
@torch.no_grad()
def evaluate(m,att,mem,dec,seed):
 r=random.Random(seed);x,y=data(seed,50,80);rows=[];gold=[];total=good=reject=wrong=queries=0
 for a,b in zip(x.tolist(),y.tolist()):
  es=[];wanted=[];focus=0
  for (op,e,v),answer in zip(a,b):
   q=r.choice(FRESH[op]).format(e=NAMES[e],v=SYN[v][2])+'?';p=parse(m,q);total+=1
   expected=(op,e if op<3 else 0,v if op==0 else 0);good+=int(p==expected);wrong+=int(p is not None and p!=expected)
   if op<2:focus=e
   if answer!=-100:queries+=1
   if p is not None:
    es.append(p)
    if answer!=-100 and p[0]>=2:wanted.append((len(es)-1,e if op==2 else focus,answer,op-2,p[0]-2))
   if len(es)%9==0:reject+=int(parse(m,'never update '+NAMES[e]) is None)
  if not es:continue
  z=torch.tensor([es]);ee=att(z)[0].argmax(-1);vv=mem(z)[0].argmax(-1)
  for k,e,v,s,ps in wanted:rows.append((int(ee[k]),int(vv[k]),ps));gold.append(target(e,v,s)[1:])
 a=torch.tensor(rows);p=gen(dec,context(*a.T));return dict(turns=total,event_exact=good,accepted_wrong=wrong,queries=queries,answered=len(rows),response_exact=int((p==torch.tensor(gold)).all(1).sum()),negative_rejected=reject)
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+126);src=next(pathlib.Path(root).rglob(f'v125b-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);m=Encoder();m.load_state_dict(ck['encoder']);att=Attention();att.load_state_dict(ck['attention']);mem=Memory();mem.load_state_dict(ck['memory']);dec=Response();dec.load_state_dict(ck['response']);att.eval();mem.eval();dec.eval()
  m.eval();old=evaluate(m,att,mem,dec,seed+126000);a=list(trainrows());x=torch.stack([vec(q) for q,_,_ in a]);y=torch.tensor([(o,v) for _,o,v in a]);opt=torch.optim.AdamW(m.parameters(),lr=.006)
  for _ in range(450):
   o,v=m(x);loss=F.cross_entropy(o,y[:,0])+F.cross_entropy(v,y[:,1],ignore_index=-100);opt.zero_grad();loss.backward();opt.step()
  m.eval();new=evaluate(m,att,mem,dec,seed+126000);assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v126-semantic',seed=seed,old=old,new=new,authority=False,caveat='Synthetic paraphrases and explicit synonym guard; one held-out synonym per value, frozen four-slot memory and decoder.')),flush=True);torch.save(dict(encoder=m.state_dict(),attention=ck['attention'],memory=ck['memory'],response=ck['response'],source_sha256=h),p/f'v126-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
