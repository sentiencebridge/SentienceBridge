"""Bounded evidence-only candidate consensus for finite symbolic search.
No held labels or target table are inputs. All generated candidates count."""
from collections import Counter
from itertools import islice
def consensus(candidates,observations,target,budget=2400,max_errors=1):
 if type(budget) is not int or not 1<=budget<=2400:raise ValueError("budget")
 if type(max_errors) is not int or max_errors not in (0,1,2):raise ValueError("errors")
 if not observations or target in observations or type(target) is not int or target<0:raise ValueError("observations")
 if any(type(k) is not int or k<0 or type(v) is not int for k,v in observations.items()):raise ValueError("observation")
 best=max_errors+1;votes=Counter();seen=set();examined=0
 for candidate in islice(candidates,budget):
  examined+=1
  table=tuple(candidate)
  if target>=len(table) or any(k>=len(table) for k in observations):raise ValueError("candidate shape")
  if table in seen:continue
  seen.add(table)
  errors=sum(table[k]!=v for k,v in observations.items())
  if errors>max_errors or errors>best:continue
  if errors<best:best=errors;votes.clear()
  votes[table[target]]+=1
 if not votes:return dict(value=None,confidence=0.,examined=examined,errors=None,compatible=0)
 top=votes.most_common();total=sum(votes.values());unique=len(top)==1 or top[0][1]>top[1][1]
 return dict(value=top[0][0] if unique else None,confidence=top[0][1]/total,examined=examined,errors=best,compatible=total)
