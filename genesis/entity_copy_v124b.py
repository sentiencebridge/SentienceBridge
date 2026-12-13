"""V124b: remove gold focus from generation path; use predicted text events only."""
import sys,json,pathlib,random,torch
from entity_copy_v124 import CopyResponse,Encoder,Memory,event,text_for,TEST,decode,context,target,digest,VOC
from contextual_memory_v121 import data
def evaluate(m,enc,mem,seed,length):
 r=random.Random(seed);x,y=data(seed,60,length);roster=['saffron','walnut','raven','coral'];rows=[];gold=[];gold_e=[];total=recognized=queries=0
 for a,b in zip(x.tolist(),y.tolist()):
  events=[];wanted=[];focus=goldfocus=0
  for (op,e,val),answer in zip(a,b):
   q=text_for(r,TEST,roster,op,e,val);p=event(enc,q,roster);total+=1
   if op<2:goldfocus=e
   if answer!=-100:queries+=1
   if p is None:continue
   recognized+=1;events.append(p);pop,pe,pv=p
   if pop<2:focus=pe
   if answer!=-100 and pop>=2:wanted.append((len(events)-1,pe if pop==2 else focus,pop-2,e if op==2 else goldfocus,answer,op-2))
  if not events:continue
  z=mem(torch.tensor([events]))[0].argmax(-1)
  for k,pe,ps,ge,answer,gs in wanted:
   rows.append((pe,int(z[k]),ps));gold.append(target(ge,answer,gs)[1:]);gold_e.append(16+ge)
 a=torch.tensor(rows);p=decode(m,context(*a.T));g=torch.tensor(gold);copies=(p==torch.tensor(gold_e)[:,None]).any(1)
 return dict(turns=total,recognized=recognized,queries=queries,answered=len(rows),exact=int((p==g).all(1).sum()),correct_entity=int(copies.sum()),faithful=int((p==torch.tensor([target(*row)[1:] for row in rows])).all(1).sum()))
def main(root):
 torch.set_num_threads(2)
 for seed in (11501,11502,11503):
  p=next(pathlib.Path(root).rglob(f'v124-{seed}.pt'));h=digest(p);ck=torch.load(p,weights_only=True);m=CopyResponse();m.load_state_dict(ck['copy_response']);m.eval();enc=Encoder();enc.load_state_dict(ck['encoder']);enc.eval();mem=Memory();mem.load_state_dict(ck['memory']);mem.eval()
  with torch.no_grad():scores={l:evaluate(m,enc,mem,seed+724000+l,l) for l in (80,160)}
  assert digest(p)==h
  print(json.dumps(dict(protocol='genesis-v124b-predicted-focus',seed=seed,scores=scores,authority=False,caveat='Predicted events drive symbolic focus and copy head; supplied four-name roster, two learned response forms. No unrestricted conversation.')),flush=True)
if __name__=='__main__':main(sys.argv[1])
