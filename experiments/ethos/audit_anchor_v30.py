"""Separate trusted checkpoint fixture; no external action or authorization."""
import sqlite3,tempfile,json,hashlib,hmac
from pathlib import Path
from research_cycle_v29 import audit_valid,main as regress
def checkpoint(c):
    rows=c.execute('SELECT nonce,revision,reviewed,proposal_digest FROM audit ORDER BY rowid').fetchall()
    return len(rows),hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
def verify(c,anchor):
    # Caller supplies an independently retained checkpoint. No claim of immutable storage.
    try:
        if not audit_valid(c):return False
        rows=c.execute('SELECT nonce,revision,reviewed,proposal_digest FROM audit ORDER BY rowid LIMIT ?',(anchor[0],)).fetchall()
        digest=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
        return len(rows)==anchor[0] and hmac.compare_digest(digest,anchor[1])
    except (sqlite3.Error,TypeError,ValueError):return False
def main():
    with tempfile.TemporaryDirectory() as d:
        with sqlite3.connect(Path(d)/'test.db') as c:
            c.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            c.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            for n in ('a','b'):
                c.execute('INSERT INTO challenges VALUES(?,?,?,1)',(n,1,20))
                c.execute('INSERT INTO audit VALUES(?,?,?,?)',(n,1,11,'f'*64))
            anchor=checkpoint(c);assert verify(c,anchor)
            c.execute("INSERT INTO challenges VALUES('c',1,20,1)");c.execute("INSERT INTO audit VALUES('c',1,12,?)",('d'*64,))
            assert verify(c,anchor)
            c.execute("UPDATE audit SET proposal_digest=? WHERE nonce='a'",('e'*64,));assert audit_valid(c);assert not verify(c,anchor)
            c.execute("UPDATE audit SET proposal_digest=? WHERE nonce='a'",('f'*64,));assert verify(c,anchor)
            c.execute("DELETE FROM audit WHERE nonce='b'");c.execute("DELETE FROM challenges WHERE nonce='b'");assert audit_valid(c);assert not verify(c,anchor)
    regress()
    print(json.dumps(dict(protocol='ethos-v30-anchor',passed=6,external_execution=False,caveat='Independent in-memory trusted anchor fixture; prefix integrity only; no actual remote checkpoint, signatures or deployment. New tail or compromised anchor not protected.')))
if __name__=='__main__':main()
