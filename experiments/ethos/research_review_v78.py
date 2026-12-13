"""V78: independent challenge scopes, altered tags, concurrent correct claims."""
import pathlib,tempfile,concurrent.futures,json
from research_review_v76 import Gate,tag
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d)/'gate.sqlite';keys={'A':b'fixture-A','B':b'fixture-B'};g=Gate(p,keys);heads=['a'*64,'b'*64];scopes=[]
  for h in heads:
   n,ex=g.issue(h,1000);rows=[dict(head=h,witness=a,tag=tag(k,h,a,n,ex)) for a,k in keys.items()];scopes.append((h,n,ex,rows))
  h,n,ex,rows=scopes[0];h2,n2,ex2,rows2=scopes[1]
  assert not g.verify(h,n2,ex,rows,1001)
  assert not g.verify(h2,n2,ex2,rows,1001)
  assert not g.verify(h,n,ex,[rows[0],dict(rows[1],tag='0'*64)],1001)
  def claim(i):
   s=scopes[i%2];return i%2,Gate(p,keys).verify(*s,1001)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:r=list(pool.map(claim,range(32)))
  assert all(sum(ok for k,ok in r if k==i)==1 for i in range(2))
  print(json.dumps(dict(protocol='ethos-v78-isolation',scopes=2,accepted=2,concurrent_denied=30,altered_denied=3,authority=False,caveat='Local fixture HMAC and SQLite; does not establish witness independence.')))
