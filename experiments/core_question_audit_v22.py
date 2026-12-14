"""V22 read-only, fresh-scene audit of frozen V21 decoders; no external model."""
import hashlib,importlib.util,itertools,json,random,sys
from pathlib import Path
import torch
from core_relation_v13 import features
from core_relation_v14 import VariableRelation
from core_question_v21 import TextDecoder,tokens
torch.set_num_threads(1)
root=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location("core",root/"core-prototype-v1.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);core=mod.Core()
known=(("how many places are occupied","count the distinct locations they occupy"),("are everyone in the same place","do they occupy one location"))
novel=(("how many sites are occupied","count the distinct regions"),("do all entities share one site","is everyone in the identical region"))
unsupported=("how many places and are all in one location","tell me where they are","what is the weather")
def scenes():
 rng=random.Random(1472200);xs=[];ys=[]
 groups=[[a for a in itertools.product(range(3),repeat=6) if len(set(a))==k] for k in (1,2,3)]
 for group in groups:
  for _ in range(30):
   a=rng.choice(group);xs.append(torch.stack([features(core,rng.randrange(3),[rng.randrange(3) for _ in range(17)]+[v]) for v in a]));ys.append(len(set(a))-1)
 return torch.stack(xs),ys
x,ys=scenes()
for seed in (1472101,1472102):
 p=root/f"question-v21-{seed}.pt";pin=hashlib.sha256(p.read_bytes()).hexdigest();ck=torch.load(p,weights_only=True)
 qv=ck["question_vocab"];av=ck["answer_vocab"];ix={w:i for i,w in enumerate(av)}
 enc=VariableRelation();enc.load_state_dict(ck["encoder"]);enc.eval()
 dec=TextDecoder(len(qv)+2,len(av));dec.load_state_dict(ck["decoder"]);dec.eval()
 @torch.no_grad()
 def infer(q):
  words=tokens(q);ids=[qv.get(w,1) for w in words];t=torch.tensor([ids]*len(x));length=torch.full((len(x),),len(ids));r=enc.representation(x);out=torch.zeros((len(x),1),dtype=torch.long)
  for _ in range(6):out=torch.cat((out,dec(r,t,length,out)[:,-1].argmax(1,keepdim=True)),1)
  return out[:,1:]
 def target(k,intent):
  if intent==0:ws=["there","is" if k==0 else "are",["one","two","three"][k],"distinct","location" if k==0 else "locations"]
  else:ws=["yes","they","share","one","location"] if k==0 else ["no","they","occupy","different","locations"]
  return [ix[w] for w in ws]+[ix["<eos>"]]
 def lexical_guard(q):
  w=tokens(q);return bool(w) and all(t in qv for t in w)
 for label,groups in (("fresh_known_words",known),("unseen_words",novel)):
  exact=total=guarded=0
  for intent,questions in enumerate(groups):
   for q in questions:
    pred=infer(q);truth=torch.tensor([target(k,intent) for k in ys]);exact+=int((pred==truth).all(1).sum());total+=len(ys);guarded+=len(ys)*int(lexical_guard(q))
  print("CORE_V22_AUDIT "+json.dumps(dict(seed=seed,split=label,raw_exact=exact,n=total,lexical_guard_accepted=guarded)),flush=True)
 # A lexical guard alone does not identify every unsupported or ambiguous intent.
 print("CORE_V22_UNSUPPORTED "+json.dumps(dict(seed=seed,n=len(unsupported),lexical_guard_accepted=sum(lexical_guard(q) for q in unsupported))),flush=True)
 assert pin==hashlib.sha256(p.read_bytes()).hexdigest()
