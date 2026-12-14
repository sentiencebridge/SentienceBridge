import importlib,random,json
v1=importlib.import_module("concept-induction-v1")
runtime=importlib.import_module("runtime-v28")
assert runtime.consensus([(0,1),(0,2)],{0:0},1)["value"] is None
assert runtime.consensus([(0,1),(0,1),(0,2)],{0:0},1)["confidence"]==.5
assert runtime.consensus([(9,1),(0,2)],{0:0},1,budget=1,max_errors=0)["value"] is None
for seed in v1.SEEDS:
 rows=v1.traces(seed);lib=[c["ops"] for c in v1.discover(rows)]
 candidates=[t for t,_,_ in v1.candidates(lib,seed+399)]
 result=[]
 for family,tasks in v1.tasks(seed+28001,rows):
  report={"seed":seed,"family":family,"n":0,"strict_correct":0,"strict_accepted":0,"robust_correct":0,"robust_accepted":0}
  rng=random.Random(seed+28002)
  for target,fit,verify in tasks:
   index=next(i for i in range(125) if i not in fit and i not in verify)
   obs={i:target[i] for i in fit+verify[:4]}
   corrupted=rng.choice(fit);obs[corrupted]=(obs[corrupted]+1)%125
   report["n"]+=1
   for name,err in (("strict",0),("robust",1)):
    d=runtime.consensus(candidates,obs,index,max_errors=err)
    report[name+"_accepted"]+=int(d["value"] is not None)
    report[name+"_correct"]+=int(d["value"]==target[index])
  print(json.dumps(report),flush=True)
