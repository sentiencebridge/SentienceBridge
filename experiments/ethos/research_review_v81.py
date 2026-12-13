"""V81 bounded local provenance chain with independent byte reads and conflict quarantine."""
import hashlib,json,tempfile,pathlib
from research_review_v80 import verify_manifest
def digest(b):return hashlib.sha256(b).hexdigest()
def read_chain(rows,root):
 if not isinstance(rows,list) or not 1<=len(rows)<=32:return None
 seen=set();prev='0'*64;blobs={};manifest=[]
 try:
  for r in rows:
   if type(r) is not dict or set(r)!={'id','sha256','previous','claim'} or r['previous']!=prev:return None
   name=r['id']
   if not isinstance(name,str) or not name.isascii() or not name.isalnum() or name in seen:return None
   seen.add(name);p=root/name
   if p.is_symlink() or not p.is_file() or p.stat().st_size>1048576:return None
   b=p.read_bytes();blobs[name]=b;manifest.append(dict(id=name,sha256=r['sha256']))
   prev=digest(json.dumps(r,sort_keys=True,separators=(',',':')).encode())
  if not verify_manifest(manifest,blobs):return None
  claims=set(r['claim'] for r in rows)
  return dict(head=prev,conflict=len(claims)>1,authority=False)
 except (OSError,ValueError,TypeError,KeyError):return None
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);rows=[];prev='0'*64
  for name,claim in [('A','supported'),('B','disputed')]:
   b=name.encode();(p/name).write_bytes(b);r=dict(id=name,sha256=digest(b),previous=prev,claim=claim);rows.append(r);prev=digest(json.dumps(r,sort_keys=True,separators=(',',':')).encode())
  assert read_chain(rows,p)['conflict'];assert read_chain(rows[::-1],p) is None;assert read_chain([rows[0],dict(rows[1],previous='0'*64)],p) is None;(p/'B').write_bytes(b'changed');assert read_chain(rows,p) is None
  print(json.dumps(dict(protocol='ethos-v81-chain',verified=2,conflict_quarantined=True,invalid_denied=3,authority=False,caveat='Local fixture reads, not independent witness identities or claim truth.')))
