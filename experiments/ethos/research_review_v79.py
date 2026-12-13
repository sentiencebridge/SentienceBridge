"""V79: bind signed attestations to an immutable evidence manifest digest."""
import json,hashlib,tempfile,pathlib
from research_review_v76 import Gate,tag
def head(records):
 if not isinstance(records,list) or not 1<=len(records)<=32:raise ValueError('records')
 seen=set()
 for r in records:
  if type(r) is not dict or set(r)!= {'id','sha256'} or type(r['id']) is not str or not 1<=len(r['id'])<=80 or r['id'] in seen or type(r['sha256']) is not str or len(r['sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['sha256']):raise ValueError('record')
  seen.add(r['id'])
 return hashlib.sha256(json.dumps(sorted(records,key=lambda r:r['id']),sort_keys=True,separators=(',',':')).encode()).hexdigest()
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  g=Gate(pathlib.Path(d)/'gate.sqlite',{'A':b'fixture-A','B':b'fixture-B'});r=[{'id':'source1','sha256':'a'*64},{'id':'source2','sha256':'b'*64}];h=head(r);assert head(r[::-1])==h;n,ex=g.issue(h,1000);rows=[dict(head=h,witness=a,tag=tag(k,h,a,n,ex)) for a,k in g.keys.items()]
  assert not g.verify(head([dict(r[0],sha256='c'*64),r[1]]),n,ex,rows,1001)
  assert not g.verify(head(r[:1]),n,ex,rows,1001)
  try:head(r+[r[0]]);raise AssertionError('duplicate')
  except ValueError:pass
  assert g.verify(h,n,ex,rows,1001);assert not g.verify(h,n,ex,rows,1002)
  print(json.dumps(dict(protocol='ethos-v79-manifest',denied=4,accepted=1,authority=False,caveat='Fixture attestations bind declared digests, not independent source truth.')))
