"""V120b: learned follow-up resolution over bounded conversation state.
Frozen V119 explicit intent and V117 decoder; supplied two-entity registry.
No pretrained model or open-domain claims.
"""
import sys,json,pathlib,zlib,torch
from torch import nn
from torch.nn import functional as F
from collections import Counter
import compositional_intent_v119 as v
import subword_intent_v118 as old
from semantic_intent_v117 import Semantic,decoder_hash,FRESH,FRESH_PAIRS,examples
from multitask_language_v115b import generate,features,answer,SLOTS,VOC
from frozen_lexical_v116 import digest
D=512
# Learned operation classes; relative references resolved against accepted turn state.
# state: none, single, ordered pair; operations: status/research current, other, first, last; compare same/reverse; reject
TRAIN=[
('status of it',0),('what is its condition',0),('report its status',0),('how is that one',0),
('what evidence does it need',1),('investigate it',1),('check its evidence',1),('research that one',1),
('status of the other one',2),('report the other entity',2),('how is the other one',2),
('research the other one',3),('check evidence for the other',3),('investigate the other entity',3),
('status of the former',4),('report the first one',4),('how is the first entity',4),
('research the former',5),('check evidence for the first one',5),('investigate the first entity',5),
('status of the latter',6),('report the second one',6),('how is the last entity',6),
('research the latter',7),('check evidence for the second one',7),('investigate the last entity',7),
('compare them again',8),('repeat the comparison',8),('contrast those two',8),
('reverse the comparison',9),('compare them in reverse',9),('swap the comparison order',9),
('what about them',10),('tell me more',10),('hello there',10),('do not compare them',10),('status and evidence for it',10),('compare it',10),('what about it',10),('status of both',10)]
TEST=[
('give me its status',0),('describe its condition',0),('what evidence should i check for it',1),('investigate that one',1),
('give me the status of the other entity',2),('what evidence is needed for the other one',3),
('report the status of the former',4),('investigate the former entity',5),
('give me the status of the latter',6),('investigate the second one',7),
('compare those two again',8),('contrast them in reverse',9),
('tell me about both',10),('do not investigate it',10),('what about that',10),('report both status and evidence',10)]
def vec(q):
 ts=old.tokens(q);x=torch.zeros(D)
 def add(s):x[zlib.crc32(s.encode())%D]+=1
 for w in ts:
  w='^'+w+'$'
  for n in (2,3,4):
   for i in range(len(w)-n+1):add('c'+w[i:i+n])
 for n in (1,2):
  for i in range(len(ts)-n+1):add('w'+' '.join(ts[i:i+n]))
 return x/max(1.,float(x.norm()))
class Context(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(D,64),nn.Tanh(),nn.Linear(64,11));self.direct=nn.Sequential(nn.Linear(v.D+2,64),nn.Tanh(),nn.Linear(64,4))
 def forward(self,x):return self.net(x)
def resolve(op,state):
 if op==10 or not state:return None
 if op in (0,1,2,3):
  if len(state)!=1:return None
  return (1+op%2,state[0] if op<2 else 1-state[0])
 if len(state)!=2:return None
 if op in (4,5,6,7):return (1+op%2,state[0 if op<6 else 1])
 return (0,state[0 if op==8 else 1])
def names(q,registry):return ' '.join(SLOTS[registry.index(t)] if t in registry else t for t in old.tokens(q))
@torch.no_grad()
def turn(m,frozen,threshold,q,registry,state):
 normalized=names(q,registry)
 # Fail closed on explicit negation in this limited command domain; not learned negation reasoning.
 ts=normalized.split()
 if 'not' in ts or 'never' in ts or ('don' in ts and 't' in ts):return None,state
 if any(s in normalized.split() for s in SLOTS):
  k,a,_=v.predict(frozen,normalized,threshold);result=None if k==3 else (k,a)
  if result is None:
   # A learned direct-query fallback, trained separately from frozen V119.
   z=m.direct(v.vec(normalized)[None]);k=int(z.argmax());slots=[SLOTS.index(t) for t in ts if t in SLOTS]
   if k!=3 and float(z.softmax(-1)[0,k])>=.7 and len(slots)==(2 if k==0 else 1) and len(set(slots))==len(slots):result=(k,slots[0])
 else:
  p=m(vec(normalized)[None]).softmax(-1)[0];op=int(p.argmax())
  result=resolve(op,state) if float(p[op])>=.5 else None
 if result is None:return None,state
 k,a=result;return result,(a,1-a) if k==0 else (a,)
def evaluate(m,frozen,threshold,decoder):
 c=Counter();errs=[]
 # Unseen entity strings are supplied by trusted registry, not inferred from text.
 for registry in [('zephyr','orion'),('lyra','nova'),('quartz','cedar')]:
  for initial in [(),(0,),(1,),(0,1),(1,0)]:
   for q,op in TEST:
    expected=resolve(op,initial);actual,after=turn(m,frozen,threshold,q,registry,initial)
    c['followups']+=1;c['correct']+=actual==expected;c['reject_total']+=expected is None;c['reject_correct']+=expected is None and actual is None;c['accepted_wrong']+=actual is not None and actual!=expected
    # Compare with most-recent heuristic using the same learned operation family.
    if op==10 or not initial:recent=None
    else:recent=(0 if op>=8 else 1+op%2,initial[-1])
    c['recent_correct']+=recent==expected
    if actual!=expected and len(errs)<15:errs.append(dict(q=q,state=initial,expected=expected,actual=actual))
    if actual is None:assert after==initial
    elif expected is not None:
     k,a=actual;ek,ea=expected
     for x,y,mask in [(14,3,(1,1)),(0,0,(0,2)),(5,5,(1,1))]:
      c['responses']+=1;c['exact']+=old.decode(decoder,k,a,features(x,y,mask))==answer(old.LABELS[ek],x,y,mask,ea,1-ea)
  # Multi-turn rollout from empty state: explicit name, pronoun, other, compare, ambiguous, ordered reference.
  for a in range(2):
   b=1-a;state=()
   seq=[(f'report the status of {registry[a]}',(1,a)),('give me its status',(1,a)),('what evidence is needed for the other one',(2,b)),(f'compare {registry[b]} with {registry[a]}',(0,b)),('give me its status',None),('give me the status of the latter',(1,a))]
   ok=True
   for q,expected in seq:
    actual,state=turn(m,frozen,threshold,q,registry,state);c['rollout_turns']+=1;c['rollout_correct']+=actual==expected;ok=ok and actual==expected
    if actual!=expected and len(errs)<25:errs.append(dict(rollout=q,expected=expected,actual=actual,state=state))
   c['rollouts']+=1;c['rollouts_exact']+=ok
 return dict(c),errs
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 assert not set(q for q,_ in TRAIN)&set(q for q,_ in TEST)
 x=torch.stack([vec(q) for q,_ in TRAIN]);y=torch.tensor([k for _,k in TRAIN]);direct=v.dataset(old.TRAIN,old.FORMS,old.NEW,old.FRESH_FORM,old.FRESH_ROOT,v.HARD);dx=torch.stack([v.vec(q) for q in direct]);dy=torch.tensor([l[0] for l in direct.values()]);p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 for seed in (11501,11502,11503):
  torch.manual_seed(seed+120);src=next(pathlib.Path(root).rglob(f'v119-{seed}.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
  frozen=v.Compositional();frozen.load_state_dict(ck['state_dict']);frozen.eval()
  decoder=Semantic();decoder.load_state_dict(ck['decoder_state']);decoder.eval();dh=decoder_hash(decoder);assert dh==ck['decoder_sha256']
  m=Context();opt=torch.optim.AdamW(m.parameters(),lr=.008)
  for _ in range(600):
   loss=F.cross_entropy(m(x),y)+F.cross_entropy(m.direct(dx),dy);opt.zero_grad();loss.backward();opt.step()
  m.eval();stats,errs=evaluate(m,frozen,ck['threshold'],decoder)
  fresh=Counter()
  for registry in [('sable','meridian'),('cobalt','vesper')]:
   for a in range(2):
    b=1-a;state=();ok=True
    seq=[(f'tell me the current condition of {registry[a]}',(1,a)),('please report its status',(1,a)),('which evidence should i check for the other entity',(2,b)),(f'compare {registry[b]} against {registry[a]} now',(0,b)),('do not report its status',None),('report the condition of the former',(1,b))]
    for q,expected in seq:
     actual,state=turn(m,frozen,ck['threshold'],q,registry,state);fresh['turns']+=1;fresh['correct']+=actual==expected;ok=ok and actual==expected
     if actual!=expected:errs.append(dict(fresh_rollout=q,expected=expected,actual=actual,state=state))
    fresh['rollouts']+=1;fresh['exact']+=ok
  retained=sum(generate(decoder,q,n)==y for _,_,q,n,y in examples(FRESH,FRESH_PAIRS));assert retained==1296
  oldtest=v.dataset(v.FRESH_TEST,v.ROOTS);r,_=v.evaluate(frozen,decoder,oldtest,ck['threshold'],decode=False);assert r['correct']==len(oldtest)
  assert before==digest(src) and dh==decoder_hash(decoder)
  print(json.dumps(dict(protocol='genesis-v120b-context',seed=seed,stats=stats,fresh_rollouts=dict(fresh),errors=errs,retained=retained,v119_retained=r,decoder_unchanged=True,authority=False,caveat='Synthetic paired entities and explicit registry; teacher-provided context states plus separate end-to-end rollouts. Not open-domain coreference.')),flush=True)
  torch.save(dict(seed=seed,source_sha256=before,decoder_sha256=dh,context_state=m.state_dict(),frozen_state=frozen.state_dict(),decoder_state=decoder.state_dict(),threshold=ck['threshold']),p/f'v120b-{seed}.pt')
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
