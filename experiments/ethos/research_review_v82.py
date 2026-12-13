"""V82 local bounded DAG provenance verification; reject cycles, missing parents and changed bytes."""
import pathlib,tempfile,json,hashlib
from research_review_v80 import verify_manifest
def digest(x):return hashlib.sha256(x).hexdigest()
def graph(rows,root):
 if not isinstance(rows,list) or not 1<=len(rows)<=32:return None
 try:
  ids={r['id'] for r in rows}
  if len(ids)!=len(rows):return None
  blobs={};by={};manifest=[]
  for r in rows:
   if set(r)!={'id','sha256','parents','claim'} or not isinstance(r['id'],str) or not r['id'].isascii() or not r['id'].isalnum() or r['claim'] not in ('supported','disputed') or not isinstance(r['parents'],list) or len(r['parents'])>8 or len(set(r['parents']))!=len(r['parents']) or not set(r['parents'])<=ids:return None
   p=root/r['id']
   if p.is_symlink() or not p.is_file() or p.stat().st_size>1048576:return None
   blobs[r['id']]=p.read_bytes();manifest.append(dict(id=r['id'],sha256=r['sha256']));by[r['id']]=r
  if not verify_manifest(manifest,blobs):return None
  seen=set();active=set()
  def visit(k):
   if k in active:raise ValueError('cycle')
   if k in seen:return
   active.add(k)
   for p in by[k]['parents']:visit(p)
   active.remove(k);seen.add(k)
  for k in by:visit(k)
  return dict(head=digest(json.dumps(sorted(rows,key=lambda r:r['id']),sort_keys=True,separators=(',',':')).encode()),conflict=len({r['claim'] for r in rows})>1,authority=False)
 except (ValueError,TypeError,KeyError,OSError):return None
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[]
  for n,parents,claim in [('A',[],'supported'),('B',['A'],'supported'),('C',['A'],'disputed'),('D',['B','C'],'supported')]:
   b=n.encode();(p/n).write_bytes(b);rows.append(dict(id=n,sha256=digest(b),parents=parents,claim=claim))
  g=graph(rows,p);assert g and g['conflict'] and graph(rows[::-1],p)==g
  assert graph([dict(rows[0],parents=['D']),*rows[1:]],p) is None
  assert graph([dict(rows[0],parents=['Z']),*rows[1:]],p) is None
  assert graph(rows+[rows[0]],p) is None
  (p/'B').write_bytes(b'changed');assert graph(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v82-dependency',nodes=4,denied=4,conflict=True,authority=False,caveat='Local bytes; no independent witness truth proof.')))
