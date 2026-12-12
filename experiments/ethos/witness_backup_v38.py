"""Online backup recovery must still honor an independently retained anchor."""
import sqlite3,tempfile,json
from pathlib import Path
from witness_v33 import update
from witness_wal_v37 import main as regress
from audit_anchor_v30 import checkpoint,verify
def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        with sqlite3.connect(root/'audit.db') as log,sqlite3.connect(root/'witness.db') as w,sqlite3.connect(root/'stale.db') as stale,sqlite3.connect(root/'fresh.db') as fresh:
            log.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            log.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)');log.commit();old=checkpoint(log)
            w.execute('CREATE TABLE anchor(id INTEGER PRIMARY KEY,n INTEGER,digest TEXT)')
            w.execute('INSERT INTO anchor VALUES(1,?,?)',old);w.commit()
            w.backup(stale)
            log.execute("INSERT INTO challenges VALUES('a',1,20,1)");log.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));log.commit()
            current=update(log,w,old);assert current and current[0]==1
            w.backup(fresh)
            assert stale.execute('SELECT n,digest FROM anchor').fetchone()==old
            assert update(log,stale,current) is None
            assert fresh.execute('SELECT n,digest FROM anchor').fetchone()==current
            assert update(log,fresh,current)==current
            assert verify(log,current)
            assert fresh.execute('PRAGMA integrity_check').fetchone()==('ok',)
    regress()
    print(json.dumps(dict(protocol='ethos-v38',passed=7,external_execution=False,caveat='Local backup and trusted external tuple in test memory; rollback of both witness and external anchor remains possible. No real witness.')))
if __name__=='__main__':main()
