"""V80 verify actual supplied evidence bytes and conflicting witness receipts locally."""
import hashlib,json,pathlib,tempfile
from research_review_v79 import head
from research_review_v76 import Gate,tag
def verify_manifest(records,blobs):
 try:
  h=head(records)
  if not isinstance(blobs,dict) or set(blobs)!={r['id'] for r in records}:return None
  if any(type(b) is not bytes or len(b)>1048576 for b in blobs.values()):return None
  if any(hashlib.sha256(blobs[r['id']]).hexdigest()!=r['sha256'] for r in records):return None
  return h
 except (ValueError,TypeError,KeyError):return None
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  blobs={'A':b'first evidence','B':b'second evidence'};rows=[{'id':k,'sha256':hashlib.sha256(b).hexdigest()} for k,b in blobs.items()];h=verify_manifest(rows,blobs);assert h
  assert verify_manifest(rows,dict(blobs,A=b'altered')) is None
  assert verify_manifest(rows,{'A':blobs['A']}) is None
  assert verify_manifest(rows,dict(blobs,C=b'extra')) is None
  keys={'W1':b'fixture-1','W2':b'fixture-2'};g=Gate(pathlib.Path(d)/'local.sqlite',keys);n,ex=g.issue(h,1000);receipts=[dict(head=h,witness=k,tag=tag(v,h,k,n,ex)) for k,v in keys.items()]
  other=head(rows[:1]);assert not g.verify(h,n,ex,[receipts[0],dict(receipts[1],head=other,tag=tag(keys['W2'],other,'W2',n,ex))],1001)
  assert g.verify(h,n,ex,receipts,1001);assert not g.verify(h,n,ex,receipts,1002)
  print(json.dumps(dict(protocol='ethos-v80-byte-provenance',verified=2,denied=5,authority=False,caveat='Local bytes and fixture HMAC; no claim of source truth or independent witness identity.')))
