"""V91 explain declared dependency conflicts with source digests and direct edges."""
from research_review_v90 import audit
from research_review_v82 import digest
import tempfile,pathlib,json
def explain(rows,root,k=4):
 a=audit(rows,root,k)
 if a is None:return None
 by={r['id']:r for r in rows}
 conflicts=[dict(members=[dict(id=i,claim=by[i]['claim'],sha256=by[i]['sha256']) for i in group],declared_edges=sorted([p,i] for i in group for p in by[i]['parents'] if p in group)) for group in a['conflicting_groups']]
 return dict(audit=a,conflicts=conflicts,authority=False,review_required=True)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,c,parents in [('A','supported',[]),('B','disputed',['A']),('C','supported',[])]:
   (p/n).write_bytes(n.encode());rows.append(dict(id=n,sha256=digest(n.encode()),parents=parents,claim=c))
  z=explain(rows,p);assert z['conflicts'][0]['declared_edges']==[['A','B']] and z['conflicts'][0]['members'][0]['sha256']==rows[0]['sha256'] and z==explain(rows[::-1],p)
  (p/'B').write_bytes(b'tamper');assert explain(rows,p) is None
 print(json.dumps(dict(protocol='ethos-v91-conflict-explanation',passed=True,authority=False)))
