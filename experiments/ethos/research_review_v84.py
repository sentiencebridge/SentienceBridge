"""V84 dependency-aware review: one vote per linked component; conflicts abstain.
Local evidence bytes only; no external authority."""
import json,tempfile,pathlib
from research_review_v83 import groups
from research_review_v82 import digest
def assess(rows,root):
 g=groups(rows,root)
 if g is None:return None
 by={r['id']:r for r in rows};counts={'supported':0,'disputed':0,'conflicted':0}
 for group in g['groups']:
  claims={by[k]['claim'] for k in group}
  counts[next(iter(claims)) if len(claims)==1 else 'conflicted']+=1
 return dict(head=g['head'],counts=counts,review_required=True,authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for k,parents,content,claim in [('A',[],b'a','supported'),('B',['A'],b'b','supported'),('C',[],b'a','disputed'),('D',[],b'd','supported')]:
   (p/k).write_bytes(content);rows.append(dict(id=k,parents=parents,sha256=digest(content),claim=claim))
  a=assess(rows,p);assert a['counts']==dict(supported=1,disputed=0,conflicted=1)
  for i in range(10):
   k='copy'+str(i);(p/k).write_bytes(b'a');rows.append(dict(id=k,parents=[],sha256=digest(b'a'),claim='supported'))
  assert assess(rows,p)['counts']==a['counts'];assert assess(rows[::-1],p)==assess(rows,p)
  (p/'D').write_bytes(b'tampered');assert assess(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v84-group-weighting',nodes=14,duplicate_inflation_denied=True,counts=a['counts'],authority=False,caveat='One group review vote is heuristic, not truth probability or independence proof.')))
