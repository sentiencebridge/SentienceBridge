"""V77 concurrent consumption stress test on local durable challenge store."""
import pathlib,tempfile,concurrent.futures,json
from research_review_v76 import Gate,tag
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d)/'gate.sqlite';keys={'A':b'fixture-A','B':b'fixture-B'};g=Gate(p,keys);head='a'*64;nonce,expiry=g.issue(head,1000);rows=[dict(head=head,witness=a,tag=tag(k,head,a,nonce,expiry)) for a,k in keys.items()]
  def claim(_):return Gate(p,keys).verify(head,nonce,expiry,rows,1001)
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:result=list(pool.map(claim,range(32)))
  assert sum(result)==1 and not Gate(p,keys).verify(head,nonce,expiry,rows,1002)
  print(json.dumps(dict(protocol='ethos-v77-concurrency',attempts=len(result),accepted=sum(result),denied=len(result)-sum(result),authority=False,caveat='Local SQLite and fixture HMAC keys; not distributed independence proof.')))
