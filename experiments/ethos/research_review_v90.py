"""V90: dependency-aware critical group audit, no authority."""
from research_review_v83 import groups
from research_review_v89 import profile
from research_review_v82 import digest
import tempfile,pathlib,json
def audit(rows,root,k=4):
 g=groups(rows,root);p=profile(rows,root,k)
 if g is None or p is None or g['head']!=p['head']:return None
 by={r['id']:r for r in rows};critical=[]
 for group in g['groups']:
  claims={by[x]['claim'] for x in group}
  if len(claims)>1:critical.append(sorted(group))
 return dict(profile=p,group_count=len(g['groups']),conflicting_groups=sorted(critical),authority=False,review_required=True)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  a=audit(rows,p);assert a and a['group_count']==2 and a['conflicting_groups']==[['A','B']] and a['profile']['first_fragile']==0
  assert audit(rows[::-1],p)==a;(p/'A').write_bytes(b'tamper');assert audit(rows,p) is None
 print(json.dumps(dict(protocol='ethos-v90-dependency-audit',passed=True,authority=False)))
