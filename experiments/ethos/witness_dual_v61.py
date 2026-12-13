"""Two local witness files; read-only agreement required. No independent administration claimed."""
import json,sqlite3,secrets,tempfile
from pathlib import Path
from witness_trigger_v60 import advance,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def current(a,b,log):
 try:
  x=a.execute('SELECT revision,kid,n,digest FROM anchor WHERE log=?',(log,)).fetchall()
  y=b.execute('SELECT revision,kid,n,digest FROM anchor WHERE log=?',(log,)).fetchall()
  return x[0] if len(x)==len(y)==1 and x==y else None
 except sqlite3.Error:return None
def main():
 with tempfile.TemporaryDirectory() as d:
  a=sqlite3.connect(Path(d)/'a.db');b=sqlite3.connect(Path(d)/'b.db')
  try:
   old=(0,'0'*64);key=secrets.token_bytes(32);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
   for db in (a,b):
    db.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
    db.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));db.commit()
   assert current(a,b,'a')==(1,'k1',*old)
   assert advance(a,key,'a',1,'k1',old,new,tag,rows);assert current(a,b,'a') is None
   assert advance(b,key,'a',1,'k1',old,new,tag,rows);assert current(a,b,'a')==(1,'k1',*new)
   b.execute('UPDATE anchor SET n=?,digest=?',old);b.commit();assert current(a,b,'a') is None
  finally:a.close();b.close()
 regress();print(json.dumps(dict(protocol='ethos-v61',passed=4,authority=False,caveat='Two local witness files, same host; no defense against coordinated rollback.')))
if __name__=='__main__':main()
