"""Commit-time constraint failure rolls back the witness update."""
import sqlite3,tempfile,secrets,json
from pathlib import Path
from witness_transaction_v48 import guarded
from witness_readonly_v49 import main as regress
from receipt_prefix_v44 import extend
from receipt_domain_v43 import sign
def main():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'w.db';old=(0,'0'*64);key=secrets.token_bytes(32);rows=[{'event':'a'}];new=extend(old,rows);tag=sign(key,'a',1,'k1',new);args=(key,'a',1,'k1',old,new,tag,rows)
        with sqlite3.connect(p) as c:
            c.execute('PRAGMA foreign_keys=ON')
            c.execute('CREATE TABLE anchor(log TEXT PRIMARY KEY,revision INTEGER,kid TEXT,n INTEGER,digest TEXT)')
            c.execute('CREATE TABLE parent(id INTEGER PRIMARY KEY)')
            c.execute('CREATE TABLE child(id INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)')
            c.execute('CREATE TRIGGER fail_commit AFTER UPDATE ON anchor BEGIN INSERT INTO child VALUES(1); END')
            c.execute('INSERT INTO anchor VALUES(?,?,?,?,?)',('a',1,'k1',*old));c.commit()
            assert not guarded(c,*args);assert not c.in_transaction
            assert c.execute('SELECT n,digest FROM anchor').fetchone()==old
            assert c.execute('SELECT count(*) FROM child').fetchone()==(0,)
            c.execute('INSERT INTO parent VALUES(1)');c.commit();assert guarded(c,*args)
        with sqlite3.connect(p) as c:assert c.execute('SELECT n,digest FROM anchor').fetchone()==new
    regress()
    print(json.dumps(dict(protocol='ethos-v50',passed=6,authority=False,caveat='Deferred constraint injection on local witness only; no independent witness.')))
if __name__=='__main__':main()
