"""Test noise-tolerant symbolic consensus with missing evidence and repeated corruption.
No held labels are passed to the search. Evaluate zero/one-error policies."""
import importlib,random,json,math
from collections import defaultdict
v1=importlib.import_module("concept-induction-v1")
runtime=importlib.import_module("runtime-v28")
experimental=importlib.import_module("runtime-v31")
for offset in (0, 3100):
 for seed in v1.SEEDS:
  rows=v1.traces(seed);lib=[c["ops"] for c in v1.discover(rows)]
  candidates=[t for t,_,_ in v1.candidates(lib,seed+399)]
  for family,tasks in v1.tasks(seed+offset+75021,rows):
   rng=random.Random(seed+offset+75022)
   result=dict(split='replay' if offset==0 else 'fresh',errors=[],disjoint_correct=0,disjoint_accepted=0,guarded_margin_accepted=0,guarded_margin_correct=0,support_brier_sum=0.,fallback_accepted=0,fallback_correct=0,seed=seed,family=family,n=0,strict_correct=0,strict_accepted=0,robust_correct=0,robust_accepted=0,agreement_correct=0,agreement_accepted=0,two_error_correct=0,two_error_accepted=0,corroborated_correct=0,corroborated_accepted=0,strict_corroborated_correct=0,strict_corroborated_accepted=0,three_subset_correct=0,three_subset_accepted=0,unanimous_correct=0,unanimous_accepted=0,partition_stable_correct=0,partition_stable_accepted=0,weighted_correct=0,weighted_accepted=0,weighted_strict_correct=0,weighted_strict_accepted=0,weighted_four_correct=0,weighted_four_accepted=0,stable_temp_correct=0,stable_temp_accepted=0,posterior_n=0,posterior_brier_sum=0.,shrunken_brier_sum=0.,high_confidence_correct=0,high_confidence_accepted=0,corroborated_high_correct=0,corroborated_high_accepted=0,one_partition_correct=0,one_partition_accepted=0,dual_partition_correct=0,dual_partition_accepted=0,conflict_guard_correct=0,conflict_guard_accepted=0,loose_conflict_correct=0,loose_conflict_accepted=0,two_witness_correct=0,two_witness_accepted=0,partition_agree_correct=0,partition_agree_accepted=0,guarded_dual_correct=0,guarded_dual_accepted=0,strict_consensus_correct=0,strict_consensus_accepted=0)
   for i,(target,fit,verify) in enumerate(tasks):
    index=rng.choice([k for k in range(125) if k not in fit and k not in verify])
    obs={k:target[k] for k in fit+verify[:4]}
    for k in sorted(obs)[::3][:1+i%5]:del obs[k]
    delta=rng.randrange(1,125)
    for k in rng.sample(list(obs),min(len(obs),(i+2)%7)):obs[k]=(obs[k]+delta)%125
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
    keys2=keys[:];random.Random(seed*1000+i+offset+75023).shuffle(keys2)
    z=[runtime.consensus(candidates,{k:obs[k] for k in keys2[j::2]},index,max_errors=1)["value"] for j in range(2)]
    stable=corroborated if corroborated is not None and corroborated in z else None
    # Weight distinct candidates by evidence mismatches, without held answers.
    weights=defaultdict(float);weights4=defaultdict(float);soft=defaultdict(float);seen=set()
    for table0 in candidates[:2400]:
     table=tuple(table0)
     if table in seen:continue
     seen.add(table);errors=sum(table[k]!=v for k,v in obs.items())
     if errors<=3:weights[table[index]]+=math.exp(-3*errors)
     if errors<=4:weights4[table[index]]+=math.exp(-3*errors);soft[table[index]]+=math.exp(-1.5*errors)
    votes=sorted(weights.items(),key=lambda z:z[1],reverse=True)
    total=sum(weights.values());weighted=votes[0][0] if votes and votes[0][1]/total>=.9 else None
    v4=sorted(weights4.items(),key=lambda z:z[1],reverse=True)
    weighted_four=v4[0][0] if v4 and v4[0][1]/sum(weights4.values())>=.95 else None
    vsoft=sorted(soft.items(),key=lambda z:z[1],reverse=True)
    stable_temp=weighted_four if vsoft and weighted_four==vsoft[0][0] and vsoft[0][1]/sum(soft.values())>=.85 else None
    if v4:
     confidence=v4[0][1]/sum(weights4.values());hit=int(v4[0][0]==target[index])
     result["posterior_n"]+=1;result["posterior_brier_sum"]+=(confidence-hit)**2
     result["shrunken_brier_sum"]+=(.98*confidence+.02*.5-hit)**2
     witnesses=[val for val in (x['value'],y['value'],*z) if val is not None]
     support=sum(val==v4[0][0] for val in witnesses)
     # Bounded adjustment, with no claim that repeated partitions are independent.
     shrink=.02 if support>=2 and support==len(witnesses) else .20
     result['support_brier_sum']+=((1-shrink)*confidence+shrink*.5-hit)**2
     if support>=2 and support==len(witnesses) and confidence>=.99 and stable_temp is not None:
      result['guarded_margin_accepted']+=1;result['guarded_margin_correct']+=hit
      assert not set(a)&set(b)
      disjoint=x['value']==y['value']==v4[0][0] and len(a)>=3 and len(b)>=3
      result['disjoint_accepted']+=int(disjoint)
      result['disjoint_correct']+=int(disjoint)*hit
      if not hit:result['errors'].append(dict(task=i,partition_sizes=[len(a),len(b)],support=support,survived=disjoint))
     if confidence>=.99 and stable_temp is not None:
      result["high_confidence_accepted"]+=1;result["high_confidence_correct"]+=hit
    corroborated_high=stable_temp if stable_temp is not None and stable_temp in (x['value'],y['value']) and stable_temp in z else None
    one_partition=stable_temp if stable_temp is not None and stable_temp in (x['value'],y['value'],*z) else None
    dual_partition=stable_temp if stable_temp is not None and stable_temp in (x['value'],y['value']) and stable_temp in z and all(v is None or v==stable_temp for v in (x['value'],y['value'],*z)) else None
    conflict_guard=stable_temp if stable_temp is not None and any(v==stable_temp for v in (x['value'],y['value'],*z)) and all(v is None or v==stable_temp for v in (x['value'],y['value'],*z)) else None
    loose_conflict=weighted_four if weighted_four is not None and any(v==weighted_four for v in (x['value'],y['value'],*z)) and all(v is None or v==weighted_four for v in (x['value'],y['value'],*z)) else None
    two_witness=loose_conflict if loose_conflict is not None and sum(v==loose_conflict for v in (x['value'],y['value'],*z))>=2 else None
    partition_agree=loose_conflict if loose_conflict is not None and loose_conflict in (x['value'],y['value']) and loose_conflict in z else None
    guarded_dual=dual_partition if dual_partition is not None and v4 and v4[0][0]==dual_partition and v4[0][1]/sum(weights4.values())>=.99 else None
    strict_consensus=guarded_dual if guarded_dual is not None and voted==guarded_dual else None
    strict_weight=weighted if weighted is not None and weighted in (x["value"],y["value"],*z) else None
    for name,v in (("strict_consensus",strict_consensus),("guarded_dual",guarded_dual),("fallback",stable_temp if stable_temp is not None and sum(v==stable_temp for v in (x['value'],y['value'],*z))>=2 and all(v is None or v==stable_temp for v in (x['value'],y['value'],*z)) else partition_agree),("partition_agree",partition_agree),("two_witness",two_witness),("loose_conflict",loose_conflict),("conflict_guard",conflict_guard),("dual_partition",dual_partition),("one_partition",one_partition),("corroborated_high",corroborated_high),("stable_temp",stable_temp),("weighted_four",weighted_four),("weighted",weighted),("weighted_strict",strict_weight),("partition_stable",stable),("unanimous",unanimous),("three_subset",voted),("strict_corroborated",both),("corroborated",corroborated),("strict",strict["value"]),("robust",robust["value"]),("agreement",agree),("two_error",two["value"])):
     result[name+"_accepted"]+=int(v is not None);result[name+"_correct"]+=int(v==target[index])
   print(json.dumps(result),flush=True)
