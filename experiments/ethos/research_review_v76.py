"""V76 local SQLite-backed issued challenges with expiry and atomic consumption."""
import sqlite3,tempfile,pathlib,json,secrets,hmac,hashlib
from research_review_v73 import witnesses
def tag(key,head,actor,nonce,expires):
 return hmac.new(key,json.dumps(['v76',head,actor,nonce,expires],separators=(',',':')).encode(),hashlib.sha256).hexdigest()
class Gate:
 def __init__(self,path,keys):
  self.path=path;self.keys=dict(keys)
  with sqlite3.connect(path) as c:c.execute('create table if not exists challenge(nonce text primary key,head text not null,expires integer not null,used integer not null default 0)')
 def issue(self,head,now):
  if type(head) is not str or len(head)!=64 or any(x not in '0123456789abcdef' for x in head) or type(now) is not int:raise ValueError('scope')
  nonce=secrets.token_hex(16);expiry=now+120
  with sqlite3.connect(self.path) as c:
   c.execute('delete from challenge where expires < ?',(now,))
   if c.execute('select count(*) from challenge').fetchone()[0]>=128:raise ValueError('capacity')
   c.execute('insert into challenge(nonce,head,expires) values(?,?,?)',(nonce,head,expiry))
  return nonce,expiry
 def verify(self,head,nonce,expires,rows,now):
  if type(now) is not int or type(expires) is not int or not now<=expires<=now+120 or type(rows) is not list or any(type(r) is not dict or set(r)!={'head','witness','tag'} for r in rows):return False
  if not witnesses(head,[{k:r[k] for k in ('head','witness')} for r in rows]):return False
  if any(r['witness'] not in self.keys or type(r['tag']) is not str or not hmac.compare_digest(r['tag'],tag(self.keys[r['witness']],head,r['witness'],nonce,expires)) for r in rows):return False
  with sqlite3.connect(self.path) as c:
   return c.execute('update challenge set used=1 where nonce=? and head=? and expires=? and used=0 and expires>=?',(nonce,head,expires,now)).rowcount==1
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d)/'review.sqlite';keys={'A':b'fixture-A','B':b'fixture-B'};g=Gate(p,keys);head='a'*64;n,ex=g.issue(head,1000)
  rows=[dict(head=head,witness=a,tag=tag(k,head,a,n,ex)) for a,k in keys.items()]
  assert not g.verify(head,n,ex,rows,ex+1)
  assert not g.verify(head,n,ex+1,rows,1001)
  assert not g.verify(head,n,ex,[rows[0],rows[0]],1001)
  assert g.verify(head,n,ex,rows,1001)
  assert not Gate(p,keys).verify(head,n,ex,rows,1002)
  print(json.dumps(dict(protocol='ethos-v76',denied=4,accepted=1,restart_replay_denied=True,authority=False,caveat='Local SQLite, trusted clock and synthetic keys; not hosted distributed authentication.')))
