"""Reject caller-owned open transactions before advancing local witness."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from receipt_witness_v46 import update,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def guarded(db,*args):
    if db.in_transaction:return False
    return update(db,*args)
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            c.execute('CREATE TABLE unrelated(x INTEGER)');old=(0,'0'*64);c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit()
            key=secrets.token_bytes(32);rows=[{'event':'a'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new);args=(key,'a',1,'k1',old,new,tag,rows)
            c.execute('INSERT INTO unrelated VALUES(1)');assert not guarded(c,*args);assert c.in_transaction;assert c.execute('SELECT x FROM unrelated').fetchone()==(1,);c.commit()
            assert guarded(c,*args);assert c.execute('SELECT n,digest FROM anchor').fetchone()==new;assert not guarded(c,*args)
    regress()
    print(json.dumps(dict(protocol='ethos-v48',passed=6,authority=False,caveat='Local wrapper prevents rollback of unrelated caller transaction; no independent witness.')))
if __name__=='__main__':main()
