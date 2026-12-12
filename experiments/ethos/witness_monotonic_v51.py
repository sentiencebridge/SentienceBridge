"""Explicit strict advancement; valid no-op receipts cannot report progress."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_transaction_v48 import guarded
from witness_commit_failure_v50 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
from audit_anchor_v32 import valid
def advance(db,key,log,rev,kid,old,new,tag,entries):
    if not valid(old) or not valid(new) or new[0]<=old[0]:return False
    return guarded(db,key,log,rev,kid,old,new,tag,entries)
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'w.db') as c:
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            old=(0,'0'*64);c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit();key=secrets.token_bytes(32)
            assert not advance(c,key,'a',1,'k1',old,old,sign(key,'a',1,'k1',old),[])
            rows=[{'event':'a'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
            assert advance(c,key,'a',1,'k1',old,new,tag,rows)
            assert not advance(c,key,'a',1,'k1',new,new,tag,[])
            assert c.execute('SELECT n,digest FROM anchor').fetchone()==new
    regress()
    print(json.dumps(dict(protocol='ethos-v51',passed=4,authority=False,caveat='Local wrapper, no independent witness.')))
if __name__=='__main__':main()
