"""V50 read-only, fresh-scene ambiguity audit of frozen V21 decoders; no external model."""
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
# Prespecified in-vocabulary negative prompts; no model or threshold tuning.
unsupported=("how many places are occupied are they all in one place",
 "are all entities in one location how many places do they occupy",
 "tell me the location","what is the location","count the entities",
 "tell me whether they occupy places","what is the number of entities",
 "are all entities occupied")
def scope(q):
 words=tokens(q)
 count=("how many" in " ".join(words) or "count" in words or "number" in words)
 same=("same" in words or "one" in words or "share" in words)
 location=bool(set(words)&{"location","locations","place","places"})
 if not location or count==same:return None
 return 0 if count else 1

def scenes(seed):
 rng=random.Random(seed);xs=[];ys=[]
 groups=[[a for a in itertools.product(range(3),repeat=6) if len(set(a))==k] for k in (1,2,3)]
 for group in groups:
  for _ in range(30):
   a=rng.choice(group);xs.append(torch.stack([features(core,rng.randrange(3),[rng.randrange(3) for _ in range(17)]+[v]) for v in a]));ys.append(len(set(a))-1)
 return torch.stack(xs),ys
x,ys=scenes(1477100)
train_x,train_y=scenes(1477101)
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
  print("CORE_V71_AUDIT "+json.dumps(dict(seed=seed,split=label,raw_exact=exact,n=total,lexical_guard_accepted=guarded)),flush=True)
 # Report scoped routing separately from learned answer accuracy.
 assert all(lexical_guard(q) for q in unsupported), "negative prompts must be in vocabulary"
 for label,groups in (("fresh_known_words",known),("unseen_words",novel)):
  correct=total=accepted=0
  for intent,questions in enumerate(groups):
   for q in questions:
    total+=1
    decision=scope(q) if lexical_guard(q) else None
    accepted+=int(decision is not None)
    correct+=int(decision==intent)
  print("CORE_V71_SCOPE "+json.dumps(dict(seed=seed,split=label,n=total,accepted=accepted,intent_correct=correct)),flush=True)
 print("CORE_V71_NEGATIVE "+json.dumps(dict(seed=seed,n=len(unsupported),lexical_accepted=sum(lexical_guard(q) for q in unsupported),scope_accepted=sum(lexical_guard(q) and scope(q) is not None for q in unsupported))),flush=True)
 # A lexical guard alone does not identify every unsupported or ambiguous intent.
 print("CORE_V71_UNSUPPORTED "+json.dumps(dict(seed=seed,n=len(unsupported),lexical_guard_accepted=sum(lexical_guard(q) for q in unsupported))),flush=True)
 # Explicit dictionary adapter is tested separately; no claim of learned synonyms.
 aliases={"sites":"places","site":"place","regions":"locations","region":"location","identical":"same"}
 def normalize(q):return " ".join(aliases.get(w,w) for w in tokens(q))
 n=correct=accepted=0
 for intent,questions in enumerate(novel):
  for q in questions:
   normalized=normalize(q)
   if lexical_guard(normalized) and scope(normalized)==intent:
    pred=infer(normalized);truth=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==truth).all(1).sum());accepted+=len(ys)
   n+=len(ys)
 print("CORE_V71_ADAPTER "+json.dumps(dict(seed=seed,n=n,accepted=accepted,exact=correct)),flush=True)
 # Learn only new token embeddings from labeled training scenes; no alias map
 # is used in this candidate, and original rows and decoder remain frozen.
 from torch import nn
 from torch.nn import functional as F
 train_forms=(("the sites they occupy count","the districts they occupy how many","how many sites do they occupy","what is the number of regions","count the sites they occupy","how many areas do they occupy","count the distinct areas","count the distinct zones","how many zones do they occupy","count the distinct districts","how many districts do they occupy","how many distinct places do they occupy","count the regions they occupy","count all the separate places","how many different areas are there","how many sectors do they occupy","count the distinct sectors","how many territories do they occupy","count the distinct territories","how many localities do they occupy","count the distinct localities"),("one zone do all entities share","one area do they occupy","do they share one site","are they in the identical region","do they occupy one region","do they share one area","are they in the same area","do they share one zone","are they in the same zone","do they share one district","are they in the same district","do all entities share one area","are they all in one zone","do all entities occupy one place","do they all share the same area","do they share one sector","are they in the same sector","do they share one territory","are they in the same territory","do they share one locality","are they in the same locality"))
 assert not set(sum(train_forms,())) & set(sum(novel,()))
 import copy
 from core_question_v21 import TRAIN
 original=copy.deepcopy(dec);base_vocab=dict(qv)
 with torch.no_grad():
  prototypes=torch.stack([torch.stack([dec.qgru(dec.qemb(torch.tensor([[qv.get(w,1) for w in tokens(q)]])))[0][0,-1] for q in group]).mean(0) for group in TRAIN])
 for arm in ('baseline','alignment'):
  dec=copy.deepcopy(original);qv=dict(base_vocab)
  old_n=dec.qemb.num_embeddings
  old_weights=dec.qemb.weight.detach().clone()
  new_words=sorted({w for g in train_forms for q in g for w in tokens(q) if w not in qv})
  qv=dict(qv)
  for i,w in enumerate(new_words):qv[w]=old_n+i
  torch.manual_seed(seed+2500)
  for par in dec.parameters():par.requires_grad_(False)
  emb=nn.Embedding(old_n+len(new_words),old_weights.shape[1],padding_idx=0)
  with torch.no_grad():
   emb.weight[:old_n].copy_(old_weights);emb.weight[old_n:].copy_(old_weights[1].expand(len(new_words),-1))
  dec.qemb=emb;opt=torch.optim.Adam([emb.weight],lr=.015)
  with torch.no_grad():train_r=enc.representation(train_x)
  schedule=[(j,q) for j,forms in enumerate(train_forms) for q in forms]
  import random
  rng=random.Random(seed+5600)
  for step in range(360):
   forms=[q for j in (0,1) for q in rng.sample(list(train_forms[j]),21)];seqs=[[qv.get(w,1) for w in tokens(q)] for q in forms];width=max(map(len,seqs))
   idx=torch.randint(len(train_y),(42,));intents=[0]*21+[1]*21;t=torch.tensor([z+[0]*(width-len(z)) for z in seqs]);lens=torch.tensor([len(z) for z in seqs])
   y=torch.tensor([target(train_y[i],j) for i,j in zip(idx,intents)]);inp=torch.cat((torch.zeros((len(idx),1),dtype=torch.long),y[:,:-1]),1)
   z=dec(train_r[idx],t,lens,inp)
   if arm=='alignment':
    # Align the question encodings to frozen mean vectors for their intent.
    state=dec.qgru(emb(t))[0][torch.arange(len(t)),lens-1]
    align=F.mse_loss(state,prototypes[torch.tensor(intents)])
   else:align=z.new_zeros(())
   loss=.5*align+F.cross_entropy(z.reshape(-1,len(av)),y.flatten())+.02*(emb.weight[old_n:]-old_weights[1]).square().mean();opt.zero_grad();loss.backward();emb.weight.grad[:old_n].zero_();opt.step()
  assert torch.equal(emb.weight[:old_n],old_weights)
  for label,groups in (("known",known),("novel",novel)):
   n=correct=0
   for intent,questions in enumerate(groups):
    for q in questions:
     pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
   print("CORE_V71_LEARNED "+json.dumps(dict(seed=seed,split=label,n=n,exact=correct,new_words=new_words,arm=arm)),flush=True)
  # New combinations of trained vocabulary; no alias mapping.
  groups=(("count the sites","how many regions do they occupy"),("do they share one region","do all entities occupy one site"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    if q in sum(train_forms,()):continue
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_COMPOSED "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("count the areas they occupy","how many areas are occupied"),("do all entities occupy one area","is everyone in the same area"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_AREA "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("count the zones they occupy","how many zones are occupied"),("do all entities occupy one zone","is everyone in the same zone"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_ZONE "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("count the districts they occupy","how many districts are occupied"),("do all entities occupy one district","is everyone in the same district"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_DISTRICT "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("what is the number of areas","count the districts"),("are all entities in one district","do all entities share one site"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_PARAPHRASE "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("how many different districts","what is the number of zones"),("do they all occupy one district","are all entities in the same site"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_FRESH "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("count all the districts","how many separate zones"),("are they all in the same region","do all entities occupy the same site"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_NEW "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("how many localities are occupied","count all the localities they occupy"),("do all entities occupy one locality","is everyone in the same locality"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_HELD "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  # Paired paraphrases with deliberately unfamiliar ordering; no additional training.
  groups=(("the localities they occupy how many","the territories they occupy count"),("one locality do all entities share","one territory do they occupy"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_INVERTED "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("how many territories are occupied","count all the separate localities"),("are all entities in one territory","do they all occupy one locality"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_NEW_ORDER "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("the regions they occupy how many","count all the territories"),("one region do all entities occupy","do they share the same territory"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_NEW_PARAPHRASE "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
  groups=(("the number of territories occupied by all entities","how many distinct localities are occupied"),("do all entities share a single territory","do they occupy the same locality"))
  n=correct=0
  for intent,questions in enumerate(groups):
   for q in questions:
    assert q not in sum(train_forms,())
    pred=infer(q);y=torch.tensor([target(k,intent) for k in ys]);correct+=int((pred==y).all(1).sum());n+=len(ys)
  print("CORE_V71_UNSEEN_ORDER "+json.dumps(dict(seed=seed,n=n,exact=correct,arm=arm)),flush=True)
 assert pin==hashlib.sha256(p.read_bytes()).hexdigest()