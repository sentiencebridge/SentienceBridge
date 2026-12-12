"""Independent local witness database with compare-and-swap. No authorization."""
import sqlite3,tempfile,json
from pathlib import Path
from audit_anchor_v32 import advance,valid,main as regress
from audit_anchor_v30 import checkpoint
def update(log,witness,expected):
    if not valid(expected) or witness.in_transaction:return None
    try:
        witness.execute('BEGIN IMMEDIATE')
        old=witness.execute('SELECT n,digest FROM anchor WHERE id=1').fetchone()
        if old!=expected:return None
        candidate=advance(log,old)
        if candidate is None:return None
        witness.execute('UPDATE anchor SET n=?,digest=? WHERE id=1',candidate)
        witness.commit();return candidate
    except (sqlite3.Error,ValueError,TypeError):return None
    finally:
        if witness.in_transaction:witness.rollback()
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'audit.db') as log,sqlite3.connect(Path(d)/'witness.db') as w:
            log.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            log.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            log.commit();old=checkpoint(log)
            w.execute('CREATE TABLE anchor(id INTEGER PRIMARY KEY,n INTEGER,digest TEXT)')
            w.execute('INSERT INTO anchor VALUES(1,?,?)',old);w.commit()
            log.execute("INSERT INTO challenges VALUES('a',1,20,1)");log.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));log.commit()
            new=update(log,w,old);assert new and new[0]==1
            assert update(log,w,old) is None
            assert update(log,w,new)==new
            log.execute("UPDATE audit SET proposal_digest=? WHERE nonce='a'",('e'*64,));log.commit()
            assert update(log,w,new) is None
            assert w.execute('SELECT n,digest FROM anchor').fetchone()==new
            log.execute('DELETE FROM audit');log.execute('DELETE FROM challenges');log.commit()
            assert update(log,w,new) is None
            assert update(log,w,(-1,new[1])) is None
    regress()
    print(json.dumps(dict(protocol='ethos-v33',passed=7,external_execution=False,caveat='Separate local witness database, not independently administered or signed; rollback of both databases still possible.')))
if __name__=='__main__':main()
