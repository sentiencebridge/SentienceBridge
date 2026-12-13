"""Compare both local witnesses to an externally supplied retained head, never derive it from them."""
import json,sqlite3,tempfile,secrets
from pathlib import Path
from witness_dual_v61 import current,main as regress
from witness_trigger_v60 import advance
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def checked(a,b,log,retained):
 if type(retained) is not tuple or len(retained)!=4:return None
 found=current(a,b,log)
 return found if found==retained else None
def main():
 with tempfile.TemporaryDirectory() as d:
  a=sqlite3.connect(Path(d)/'a.db');b=sqlite3.connect(Path(d)/'b.db')
  try:
   old=(0,'0'*64);key=secrets.token_bytes(32);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
   for db in (a,b):
    db.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
    db.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));db.commit()
    assert advance(db,key,'a',1,'k1',old,new,tag,rows)
   retained=(1,'k1',*new);assert checked(a,b,'a',retained)==retained
   for db in (a,b):db.execute('UPDATE anchor SET n=?,digest=?',old);db.commit()
   assert current(a,b,'a')==(1,'k1',*old)
   assert checked(a,b,'a',retained) is None;assert checked(a,b,'a',None) is None
  finally:a.close();b.close()
 regress();print(json.dumps(dict(protocol='ethos-v62',passed=4,authority=False,caveat='External retained head simulated in test; independently administered persistence not implemented.')))
if __name__=='__main__':main()
