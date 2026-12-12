"""Single-use review challenge; local SQLite fixture, no external authorization."""
import json,sqlite3,tempfile,concurrent.futures
from pathlib import Path
from research_cycle_v26 import review as prior,sign
from research_cycle_v28 import main as regress
from research_cycle_v16 import digest
from research_cycle_v8 import FIELDS
from research_cycle_v13 import PERSPECTIVES
def audit_valid(c):
    rows=c.execute('SELECT nonce,revision,reviewed,proposal_digest FROM audit ORDER BY rowid').fetchall()
    used=c.execute('SELECT nonce,revision FROM challenges WHERE used=1 ORDER BY nonce').fetchall()
    return sorted((r[0],r[1]) for r in rows)==used and all(type(r[2]) is int and isinstance(r[3],str) and len(r[3])==64 for r in rows)
def review(db,proposals,records,registry,keys,revision,now,store,challenge):
    deny=dict(status='review',candidates=[],external_execution=False)
    try:
        if type(now) is not int:return deny
        with sqlite3.connect(db,timeout=5,isolation_level=None) as c:
            c.execute('BEGIN IMMEDIATE')
            if not audit_valid(c):c.rollback();return deny
            row=c.execute('SELECT revision,expires,used FROM challenges WHERE nonce=?',(challenge,)).fetchone()
            if row is None or row[0]!=revision or now>=row[1] or row[2]:
                c.rollback();return deny
            r=prior(proposals,records,registry,keys,revision,now,store,challenge)
            if r['status']!='candidate_for_review':
                c.rollback();return r
            assert not r['external_execution']
            assert c.execute('UPDATE challenges SET used=1 WHERE nonce=? AND used=0',(challenge,)).rowcount==1
            c.execute('INSERT INTO audit VALUES(?,?,?,?)',(challenge,revision,now,digest(proposals)))
            c.commit();return r
    except (sqlite3.Error,TypeError,ValueError,KeyError):return deny
def main():
    p=dict(id='a',text='synthetic welfare review',evidence=['e1'],checks=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False),intervals={k:[2,3] for k in PERSPECTIVES})
    store={'e1':{'text':'synthetic observation'}};keys={'fixture-A':b'A'*32,'fixture-B':b'B'*32};reg={};rs=[];nonce='a'*32
    for who,key in keys.items():
        e=dict(group=who,evidenceId='e1',contentDigest=digest(store['e1']),revision=1,validFrom=10,validUntil=20,revoked=False);reg[(who,'s')]=e
        r=dict(id='a',digest=digest(p),revision=1,reviewer=who,sourceId='s',facts='supported');rs.append(dict(record=r,mac=sign(r,e,key,nonce)))
    with tempfile.TemporaryDirectory() as d:
        db=str(Path(d)/'review.sqlite')
        with sqlite3.connect(db) as c:
            c.execute('CREATE TABLE challenges(nonce TEXT PRIMARY KEY,revision INTEGER,expires INTEGER,used INTEGER)')
            c.execute('INSERT INTO challenges VALUES(?,?,?,0)',(nonce,1,19))
            c.execute('CREATE TABLE audit(nonce TEXT PRIMARY KEY,revision INTEGER,reviewed INTEGER,proposal_digest TEXT)')
            c.execute('CREATE TRIGGER simulated_failure BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,\'test failure\'); END')
        call=lambda records=rs,now=11,challenge=nonce:review(db,[p],records,reg,keys,1,now,store,challenge)
        assert call(now=19)['status']=='review'
        assert call(challenge='b'*32)['status']=='review'
        assert call(records=rs[:-1])['status']!='candidate_for_review'
        assert call()['status']=='review'
        with sqlite3.connect(db) as c:
            assert c.execute('SELECT used FROM challenges').fetchone()==(0,)
            assert c.execute('SELECT count(*) FROM audit').fetchone()==(0,)
            c.execute('DROP TRIGGER simulated_failure')
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(lambda _:call(),range(32)))
        assert sum(r['status']=='candidate_for_review' for r in results)==1
        assert not any(r['external_execution'] for r in results)
        assert call()['status']=='review'
        with sqlite3.connect(db) as c:
            assert c.execute('SELECT nonce,revision,reviewed,proposal_digest FROM audit').fetchall()==[(nonce,1,11,digest([p]))]
        with sqlite3.connect(db) as c:
            assert audit_valid(c)
            c.execute('DELETE FROM audit')
            assert not audit_valid(c)
            c.execute('INSERT INTO challenges VALUES(?,?,?,0)',('b'*32,1,19))
        assert call(challenge='b'*32)['status']=='review'
    regress()
    print(json.dumps(dict(protocol='ethos-v29-audit-reconcile',passed=13,concurrent_attempts=32,candidates=1,caveat='Disposable SQLite, public fixture keys, no real reviewer identities or external authorization. Audit insertion and challenge consumption atomic; injected audit failure rolls both back; consumed challenges must match audit rows. Detects missing records, not coordinated tampering or cryptographic immutability.')),flush=True)
if __name__=='__main__':main()
