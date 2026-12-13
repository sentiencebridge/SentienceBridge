"""Retained witness check after both local databases close and reopen."""
import json,sqlite3,tempfile
from pathlib import Path
from witness_retained_v62 import checked,main as regress
def main():
 with tempfile.TemporaryDirectory() as d:
  paths=[Path(d)/x for x in ('a.db','b.db')]
  retained=(1,'k1',1,'a'*64)
  for p in paths:
   with sqlite3.connect(p) as db:
    db.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
    db.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',*retained))
  a,b=[sqlite3.connect(p) for p in paths]
  try:
   assert checked(a,b,'a',retained)==retained
   b.execute('DELETE FROM anchor');b.commit();assert checked(a,b,'a',retained) is None
  finally:a.close();b.close()
 regress();print(json.dumps(dict(protocol='ethos-v63',passed=2,authority=False,caveat='Local reopened databases and externally supplied fixture head; not independent administration.')))
if __name__=='__main__':main()
