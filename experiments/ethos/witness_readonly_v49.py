"""Read-only and locked witness failures must not advance retained anchor."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_transaction_v48 import guarded,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'w.db';old=(0,'0'*64);key=secrets.token_bytes(32);rows=[{'event':'a'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new);args=(key,'a',1,'k1',old,new,tag,rows)
        with sqlite3.connect(p) as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)');c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit()
            with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as ro:
                assert not guarded(ro,*args);assert ro.execute('SELECT n,digest FROM anchor').fetchone()==old
            c.execute('BEGIN IMMEDIATE')
            with sqlite3.connect(p,timeout=.01) as other:assert not guarded(other,*args)
            c.rollback();assert c.execute('SELECT n,digest FROM anchor').fetchone()==old
            assert guarded(c,*args);assert c.execute('SELECT n,digest FROM anchor').fetchone()==new
    regress()
    print(json.dumps(dict(protocol='ethos-v49',passed=5,authority=False,caveat='Local locked/read-only database failure recovery, no independent witness.')))
if __name__=='__main__':main()
