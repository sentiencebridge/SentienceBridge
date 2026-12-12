"""Retained witness rejects stale authenticated receipt after process-style reopen."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance
from witness_domains_v52 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'w.db';key=secrets.token_bytes(32);old=(0,'0'*64);rows=[{'event':'one'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
        with sqlite3.connect(p) as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)');c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit();assert advance(c,key,'a',1,'k1',old,new,tag,rows)
        with sqlite3.connect(p) as c:
            assert not advance(c,key,'a',1,'k1',old,new,tag,rows);assert c.execute('SELECT n,digest FROM anchor').fetchone()==new
            more=[{'event':'two'}];end=extend(new,more);assert advance(c,key,'a',1,'k1',new,end,sign(key,'a',1,'k1',end),more)
        with sqlite3.connect(p) as c:assert c.execute('SELECT n,digest FROM anchor').fetchone()==end
    regress();print(json.dumps(dict(protocol='ethos-v53',passed=5,authority=False,caveat='Local retained witness; no independent administrator or joint rollback protection.')))
if __name__=='__main__':main()
