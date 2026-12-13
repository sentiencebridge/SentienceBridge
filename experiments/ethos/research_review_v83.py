"""V83 conservatively group evidence with shared roots or byte hashes; never claim independence."""
import json,tempfile,pathlib
from research_review_v82 import graph,digest
def groups(rows,root):
 g=graph(rows,root)
 if not g:return None
 by={r['id']:r for r in rows};memo={}
 def roots(k):
  if k not in memo:memo[k]={k} if not by[k]['parents'] else set().union(*(roots(p) for p in by[k]['parents']))
  return memo[k]
 components=[{k} for k in by]
 for i,a in enumerate(rows):
  for b in rows[i+1:]:
   if a['sha256']==b['sha256'] or roots(a['id'])&roots(b['id']):
    x=next(s for s in components if a['id'] in s);y=next(s for s in components if b['id'] in s)
    if x is not y:x.update(y);components.remove(y)
 return dict(head=g['head'],groups=sorted([sorted(s) for s in components]),conflict=g['conflict'],authority=False)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for k,parents,content,claim in [('A',[],b'one','supported'),('B',['A'],b'two','supported'),('C',[],b'one','disputed'),('D',[],b'four','supported')]:
   (p/k).write_bytes(content);rows.append(dict(id=k,parents=parents,sha256=digest(content),claim=claim))
  r=groups(rows,p);assert r['groups']==[['A','B','C'],['D']] and r['conflict'];assert groups(rows[::-1],p)==r
  (p/'D').write_bytes(b'tamper');assert groups(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v83-correlation',nodes=4,groups=2,conflict=True,tamper_denied=True,authority=False,caveat='Declared roots and byte equality only; independence not proven.')))
