"""V125b: independent unfamiliar wording diagnostic and new encoder candidate.
Frozen attention, memory, response and original checkpoint; no unrestricted language claim."""
import sys,json,pathlib,torch,re
from torch.nn import functional as F
from raw_memory_v122b import Encoder,vec,TRAIN,VALUES,event
from frozen_lexical_v116 import digest
EXTRA=[['please mark {e} as {v}','{e} should be {v}','change {e} to {v}'],['let us discuss {e}','turn our attention to {e}','now focus on {e}'],['please tell me the condition of {e}','give me an update on {e}','what status does {e} have'],['give me its current status','what condition is it in','tell me how it is doing'],['tell me a story','sing me a song','do not change {e}','how is the weather']]
HOLDOUT=[['please record {e} as {v}','revise {e} status to {v}'],['shift our attention to {e}','let us focus on {e}'],['can you tell me {e} status','give the condition of {e}'],['what is its current condition','tell me its status please'],['never mark {e} as {v}','do not record {e} as {v}','tell me a riddle','what is the weather today']]
ROSTER=['saffron','linden','coral','raven']
def words(q):return re.findall(r"[a-z0-9]+",q.lower())
def candidate(m,q):
 ts=words(q);names=[ROSTER.index(w) for w in ts if w in ROSTER]
 if any(w in ts for w in ('not','never','don','cannot')):return None
 z=vec(' '.join('slotname' if w in ROSTER else w for w in ts));o,v=m(z[None]);op=int(o.argmax(-1));val=int(v.argmax(-1))
 if op==4 or (len(names)!=1 if op<3 else len(names)!=0):return None
 if op==0 and (sum(w in VALUES for w in ts)!=1 or VALUES[val] not in ts):return None
 return (op,names[0] if names else 0,val if op==0 else 0)
def rows(forms):
 for op,group in enumerate(forms):
  for f in group:
   for v in range(4):
    yield f.format(e='slotname',v=VALUES[v]),op,v if op==0 else -100
def score(m,which):
 total=correct=wrong=reject=reject_ok=0
 for op,group in enumerate(HOLDOUT):
  for f in group:
   for e in range(4):
    for v in range(4):
     q=f.format(e=ROSTER[e],v=VALUES[v])+'?';actual=which(m,q);expected=None if op==4 else (op,e if op<3 else 0,v if op==0 else 0)
     total+=1;correct+=int(actual==expected);wrong+=int(actual is not None and actual!=expected)
     if op==4:reject+=1;reject_ok+=int(actual is None)
 return dict(total=total,correct=correct,accepted_wrong=wrong,rejects=reject,reject_correct=reject_ok)
def main(root,out):
 torch.set_num_threads(2);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+125);src=next(pathlib.Path(root).rglob(f'v125-{seed}.pt'));h=digest(src);ck=torch.load(src,weights_only=True);base=Encoder();base.load_state_dict(ck['encoder']);base.eval();m=Encoder();m.load_state_dict(ck['encoder']);opt=torch.optim.AdamW(m.parameters(),lr=.005)
  a=list(rows(TRAIN))+list(rows(EXTRA));x=torch.stack([vec(q) for q,_,_ in a]);y=torch.tensor([(o,v) for _,o,v in a])
  for _ in range(350):
   o,v=m(x);loss=F.cross_entropy(o,y[:,0])+F.cross_entropy(v,y[:,1],ignore_index=-100);opt.zero_grad();loss.backward();opt.step()
  m.eval()
  with torch.no_grad():old=score(base,lambda m,q:event(m,q,ROSTER));normalized=score(base,candidate);new=score(m,candidate)
  assert digest(src)==h
  print(json.dumps(dict(protocol='genesis-v125b-unfamiliar-wording',seed=seed,old=old,normalization_only=normalized,candidate=new,source_unchanged=True,authority=False,caveat='Synthetic held-out templates with punctuation; lexical value guard, supplied roster; event classifier only, not end-to-end response accuracy.')),flush=True)
  torch.save(dict(encoder=m.state_dict(),attention=ck['attention'],memory=ck['memory'],response=ck['response'],source_sha256=h),p/f'v125b-{seed}.pt')
if __name__=='__main__':main(*sys.argv[1:])
