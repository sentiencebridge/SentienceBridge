"""Strict monotonic trusted checkpoint advancement, local fixture only."""
import sqlite3,tempfile,json,re
from pathlib import Path
from audit_anchor_v30 import checkpoint,verify,main as regress
def valid(anchor):
    return type(anchor) is tuple and len(anchor)==2 and type(anchor[0]) is int and anchor[0]>=0 and type(anchor[1]) is str and re.fullmatch('[0-9a-f]{64}',anchor[1]) is not None
def advance(c,anchor):
    # A single SQLite read snapshot; caller must explicitly retain the trusted anchor elsewhere.
    if not valid(anchor) or c.in_transaction:return None
    try:
        c.execute('BEGIN')
        if not verify(c,anchor):return None
        new=checkpoint(c)
        return new if new[0]>=anchor[0] else None
    except (sqlite3.Error,ValueError,TypeError):return None
    finally:
        if c.in_transaction:c.rollback()
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'test.db') as c:
            c.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            c.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            c.commit();old=checkpoint(c);assert advance(c,old)==old
            for bad in (None,(),(-1,old[1]),(True,old[1]),(0,'z'*64),[0,old[1]],(0,old[1].upper())):
                assert advance(c,bad) is None
            c.execute("INSERT INTO challenges VALUES('a',1,20,1)");c.execute("INSERT INTO audit VALUES('a',1,11,?)",('f'*64,));assert advance(c,old) is None;c.commit()
            new=advance(c,old);assert new and new[0]==1 and advance(c,new)==new
            c.execute("UPDATE audit SET proposal_digest=? WHERE nonce='a'",('e'*64,));c.commit();assert advance(c,new) is None
            c.execute("DELETE FROM audit");c.execute("DELETE FROM challenges");c.commit();assert advance(c,new) is None
        assert advance(c, (0,'0'*64)) is None
    regress()
    print(json.dumps(dict(protocol='ethos-v32',passed=13,external_execution=False,caveat='Local snapshot and caller-retained anchor; no external witness, signature, production authority or proof of truth. Old anchor rollback at caller remains possible.')))
if __name__=='__main__':main()
