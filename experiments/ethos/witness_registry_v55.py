"""Ensure a failed receipt never modifies another registry row."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_monotonic_v51 import advance
from witness_revision_v54 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.executemany('INSERT INTO anchor VALUES(?,?,?,?,?)',[(x,2,'k2',*old) for x in ('a','b')]);c.commit()
            key=secrets.token_bytes(32);rows=[{'event':'one'}];new=extend(old,rows)
            tag=sign(key,'a',2,'k2',new)
            before=c.execute('SELECT * FROM anchor ORDER BY log').fetchall()
            assert not advance(c,key,'b',2,'k2',old,new,tag,rows)
            assert not advance(c,key,'a',1,'k2',old,new,tag,rows)
            assert c.execute('SELECT * FROM anchor ORDER BY log').fetchall()==before
            assert advance(c,key,'a',2,'k2',old,new,tag,rows)
            assert c.execute('SELECT n,digest FROM anchor WHERE log="b"').fetchone()==old
    regress();print(json.dumps(dict(protocol='ethos-v55',passed=5,authority=False,caveat='Local registry fixture, independent witness still absent.')))
if __name__=='__main__':main()
