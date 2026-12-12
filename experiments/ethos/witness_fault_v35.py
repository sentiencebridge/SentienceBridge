"""Witness write fault must not advance trusted checkpoint; disposable local databases."""
import sqlite3,tempfile,json
from pathlib import Path
from witness_v33 import update
from witness_concurrency_v34 import main as regress
from audit_anchor_v30 import checkpoint
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'audit.db') as log,sqlite3.connect(Path(d)/'witness.db') as w:
            log.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            log.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            log.commit();old=checkpoint(log)
            w.execute('CREATE TABLE anchor(id INTEGER PRIMARY KEY,n INTEGER,digest TEXT)')
            w.execute('INSERT INTO anchor VALUES(1,?,?)',old);w.commit()
            log.execute("INSERT INTO challenges VALUES('a',1,20,1)")
            log.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));log.commit()
            w.execute("CREATE TRIGGER fail_write BEFORE UPDATE ON anchor BEGIN SELECT RAISE(ABORT,'fixture'); END");w.commit()
            assert update(log,w,old) is None
            assert not w.in_transaction
            assert w.execute('SELECT n,digest FROM anchor').fetchone()==old
            w.execute('DROP TRIGGER fail_write');w.commit()
            new=update(log,w,old);assert new and new[0]==1
            assert update(log,w,old) is None
    regress()
    print(json.dumps(dict(protocol='ethos-v35',passed=5,external_execution=False,caveat='Injected SQL write failure, not hardware crash or independently administered witness.')))
if __name__=='__main__':main()
