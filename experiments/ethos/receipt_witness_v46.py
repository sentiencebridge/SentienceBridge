"""Transactional retained local witness for domain-bound receipt extensions."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from receipt_chain_v45 import accept,main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def update(db,key,log,rev,kid,old,new,tag,entries):
    if not accept(key,log,rev,kid,old,new,tag,entries):return False
    try:
        db.execute("BEGIN IMMEDIATE")
        cur=db.execute("UPDATE anchor SET n=?,digest=? WHERE log=? AND revision=? AND kid=? AND n=? AND digest=?",(*new,log,rev,kid,*old))
        if cur.rowcount!=1:db.rollback();return False
        db.commit();return True
    except sqlite3.Error:
        db.rollback();return False
def main():
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'witness.db';key=secrets.token_bytes(32);old=(0,'0'*64);rows=[{'event':'first'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new)
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)');db.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));db.commit()
            assert update(db,key,'a',1,'k1',old,new,tag,rows)
            assert not update(db,key,'a',1,'k1',old,new,tag,rows)
            fork=extend(old,[{'event':'fork'}]);assert not update(db,key,'a',1,'k1',old,fork,sign(key,'a',1,'k1',fork),[{'event':'fork'}])
        with sqlite3.connect(path) as db:
            assert db.execute('SELECT n,digest FROM anchor').fetchone()==new
            end=extend(new,[{'event':'second'}]);assert update(db,key,'a',1,'k1',new,end,sign(key,'a',1,'k1',end),[{'event':'second'}])
            assert not update(db,key,'a',2,'k1',end,end,sign(key,'a',2,'k1',end),[])
    regress()
    print(json.dumps(dict(protocol='ethos-v46',passed=6,authority=False,caveat='Local witness CAS across reopen, no independent administration or protection against joint rollback.')))
if __name__=='__main__':main()
