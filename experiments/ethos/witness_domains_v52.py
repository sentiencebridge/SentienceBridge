"""Verify independent log rows cannot advance one another."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.executemany('INSERT INTO anchor VALUES(?,?,?,?,?)',[(x,1,'k1',*old) for x in ('a','b')]);c.commit()
            key=secrets.token_bytes(32);rows=[{'event':'a'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
            assert not advance(c,key,'b',1,'k1',old,new,tag,rows)
            assert advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert c.execute('SELECT n,digest FROM anchor WHERE log=?',('b',)).fetchone()==old
            assert not advance(c,key,'a',2,'k1',old,new,tag,rows)
            assert advance(c,key,'b',1,'k1',old,new,sign(key,'b',1,'k1',new),rows)
            assert c.execute('SELECT count(*) FROM anchor WHERE n=1').fetchone()==(2,)
    regress()
    print(json.dumps(dict(protocol='ethos-v52',passed=6,authority=False,caveat='Same host and shared test key; not independent administration or joint rollback protection.')))
if __name__=='__main__':main()
