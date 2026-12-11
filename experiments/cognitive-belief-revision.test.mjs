import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyBeliefs,reviseBelief} from './cognitive-belief-revision.mjs';
test('requires independent sources and keeps original evidence',()=>{
 let b=emptyBeliefs();
 b=reviseBelief(b,{claimId:'claim_a',evidenceId:'e1',source:'s1',stance:'supports'});
 b=reviseBelief(b,{claimId:'claim_a',evidenceId:'e2',source:'s1',stance:'supports'});
 assert.equal(b.claims.claim_a.assessment,'insufficient-independent-evidence');
 b=reviseBelief(b,{claimId:'claim_a',evidenceId:'e3',source:'s2',stance:'supports'});
 assert.equal(b.claims.claim_a.assessment,'provisionally-supported');
 b=reviseBelief(b,{claimId:'claim_a',evidenceId:'e4',source:'s3',stance:'contradicts'});
 assert.equal(b.claims.claim_a.assessment,'contested');assert.equal(b.history.length,4);
});
test('contradictory stances from one source do not count as independent evidence',()=>{
 let b=emptyBeliefs();b=reviseBelief(b,{claimId:'claim_b',evidenceId:'e1',source:'same',stance:'supports'});
 b=reviseBelief(b,{claimId:'claim_b',evidenceId:'e2',source:'same',stance:'contradicts'});
 assert.equal(b.claims.claim_b.assessment,'insufficient-independent-evidence');
 assert.throws(()=>reviseBelief(b,{claimId:'claim_b',evidenceId:'e1',source:'other',stance:'supports'}));
});
