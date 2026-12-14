"""Mixed clean/corrupt observations: compare exact search, robust search and
a predeclared robust confidence gate; no held targets enter the gate."""
import importlib,random,json
v1=importlib.import_module("concept-induction-v1")
runtime=importlib.import_module("runtime-v28")
for seed in v1.SEEDS:
 rows=v1.traces(seed);lib=[c["ops"] for c in v1.discover(rows)]
 candidates=[t for t,_,_ in v1.candidates(lib,seed+399)]
 for family,tasks in v1.tasks(seed+29001,rows):
  rng=random.Random(seed+29002)
  result=dict(seed=seed,family=family,n=0,clean_n=0,corrupt_n=0,strict_correct=0,strict_accepted=0,robust_correct=0,robust_accepted=0,gated_correct=0,gated_accepted=0)
  for i,(target,fit,verify) in enumerate(tasks):
   index=rng.choice([k for k in range(125) if k not in fit and k not in verify])
   obs={k:target[k] for k in fit+verify[:4]}
   corrupted=i%2==1
   if corrupted:
    k=rng.choice(fit);obs[k]=(obs[k]+1)%125
   result["n"]+=1;result["corrupt_n" if corrupted else "clean_n"]+=1
   strict=runtime.consensus(candidates,obs,index,max_errors=0)
   robust=runtime.consensus(candidates,obs,index,max_errors=1)
   gated=robust["value"] if robust["confidence"]==1. and robust["compatible"]>=2 else None
   for name,v in (("strict",strict["value"]),("robust",robust["value"]),("gated",gated)):
    result[name+"_accepted"]+=int(v is not None);result[name+"_correct"]+=int(v==target[index])
  print(json.dumps(result),flush=True)
