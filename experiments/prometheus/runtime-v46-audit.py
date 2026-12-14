"""Test noise-tolerant symbolic consensus with missing evidence and repeated corruption.
No held labels are passed to the search. Evaluate zero/one-error policies."""
import importlib,random,json
v1=importlib.import_module("concept-induction-v1")
runtime=importlib.import_module("runtime-v28")
experimental=importlib.import_module("runtime-v31")
for seed in v1.SEEDS:
 rows=v1.traces(seed);lib=[c["ops"] for c in v1.discover(rows)]
 candidates=[t for t,_,_ in v1.candidates(lib,seed+399)]
 for family,tasks in v1.tasks(seed+46001,rows):
  rng=random.Random(seed+46002)
  result=dict(seed=seed,family=family,n=0,strict_correct=0,strict_accepted=0,robust_correct=0,robust_accepted=0,agreement_correct=0,agreement_accepted=0,two_error_correct=0,two_error_accepted=0,corroborated_correct=0,corroborated_accepted=0,strict_corroborated_correct=0,strict_corroborated_accepted=0,three_subset_correct=0,three_subset_accepted=0,unanimous_correct=0,unanimous_accepted=0,partition_stable_correct=0,partition_stable_accepted=0)
  for i,(target,fit,verify) in enumerate(tasks):
   index=rng.choice([k for k in range(125) if k not in fit and k not in verify])
   obs={k:target[k] for k in fit+verify[:4]}
   for k in rng.sample(list(obs),2):del obs[k]
   for k in rng.sample(list(obs),i%4):obs[k]=(obs[k]+1)%125
   result["n"]+=1
   strict=runtime.consensus(candidates,obs,index,max_errors=0);robust=runtime.consensus(candidates,obs,index,max_errors=1)
   # Test independent evidence subsets, not a minimum duplicate-table count.
   # A disjoint corroboration must predict the same target; it is not proof.
   keys=list(obs);rng.shuffle(keys);a={k:obs[k] for k in keys[:5]};b={k:obs[k] for k in keys[5:]}
   x=runtime.consensus(candidates,a,index,max_errors=1);y=runtime.consensus(candidates,b,index,max_errors=1)
   agree=robust["value"] if robust["value"] is not None and x["value"]==y["value"]==robust["value"] else None
   two=experimental.consensus(candidates,obs,index,max_errors=2)
   # Require full two-error agreement with at least one disjoint subset.
   corroborated=two["value"] if two["confidence"]==1 and two["value"] is not None and (x["value"]==two["value"] or y["value"]==two["value"]) else None
   both=two["value"] if two["confidence"]==1 and two["value"] is not None and x["value"]==two["value"] and y["value"]==two["value"] else None
   subsets=[runtime.consensus(candidates,{k:obs[k] for k in keys[j::3]},index,max_errors=1)["value"] for j in range(3)]
   voted=two["value"] if two["value"] is not None and sum(v==two["value"] for v in subsets)>=2 else None
   unanimous=two["value"] if two["value"] is not None and all(v==two["value"] for v in subsets) else None
   # Two independently shuffled disjoint partitions; require stable consensus.
   keys2=keys[:];random.Random(seed*1000+i).shuffle(keys2)
   z=[runtime.consensus(candidates,{k:obs[k] for k in keys2[j::2]},index,max_errors=1)["value"] for j in range(2)]
   stable=corroborated if corroborated is not None and corroborated in z else None
   for name,v in (("partition_stable",stable),("unanimous",unanimous),("three_subset",voted),("strict_corroborated",both),("corroborated",corroborated),("strict",strict["value"]),("robust",robust["value"]),("agreement",agree),("two_error",two["value"])):
    result[name+"_accepted"]+=int(v is not None);result[name+"_correct"]+=int(v==target[index])
  print(json.dumps(result),flush=True)
