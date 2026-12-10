import test from 'node:test';
import assert from 'node:assert/strict';
import {simulateVerifiedBeliefRevision} from './cognitive-verified-belief-simulation.mjs';
const memories=[
 {text:'Hypothesis supports proposal.',source:'synthetic:a'},
 {text:'Hypothesis supports proposal.',source:'synthetic:b'}
];
const check=(id,memoryIndex,status,verifier)=>({id,memoryIndex,status,verifier,method:'synthetic:independent_review'});
const approvals=['reviewer_a','reviewer_b'];
test('holds all observations without authenticated reviewer approvals',()=>{
 const r=simulateVerifiedBeliefRevision(memories,{claimId:'claim_hypothesis',verificationChecks:[
  check('check_a',0,'verified','reviewer_a'),check('check_b',0,'verified','reviewer_b')
 ]});
 assert.equal(r.claim.assessment,'unassessed');
 assert.equal(r.applied.length,0);
 assert.equal(r.held.length,1);
});
test('two separately reviewed evidence items support provisional belief',()=>{
 const checks=[
  check('check_a',0,'verified','reviewer_a'),check('check_b',0,'verified','reviewer_b'),
  check('check_c',1,'verified','reviewer_a'),check('check_d',1,'verified','reviewer_b')
 ];
 const r=simulateVerifiedBeliefRevision(memories,{claimId:'claim_hypothesis',verificationChecks:checks,authenticatedVerifiers:approvals});
 assert.equal(r.claim.assessment,'provisionally-supported');
 assert.equal(r.applied.length,2);
 assert.equal(r.history.length,2);
});
test('conflicting verification remains held, not rewritten',()=>{
 const r=simulateVerifiedBeliefRevision(memories,{claimId:'claim_hypothesis',verificationChecks:[
  check('check_a',0,'verified','reviewer_a'),check('check_b',0,'refuted','reviewer_b')
 ],authenticatedVerifiers:approvals});
 assert.equal(r.claim.assessment,'unassessed');
 assert.equal(r.applied.length,0);
 assert.equal(r.held[0].reason,'conflicting-verification');
});
test('shared evidence origin cannot create independent corroboration',()=>{
 const sameOrigin=memories.map(m=>({...m,origin:'synthetic:original'}));
 const checks=[
  check('check_a',0,'verified','reviewer_a'),check('check_b',0,'verified','reviewer_b'),
  check('check_c',1,'verified','reviewer_a'),check('check_d',1,'verified','reviewer_b')
 ];
 const r=simulateVerifiedBeliefRevision(sameOrigin,{claimId:'claim_hypothesis',verificationChecks:checks,authenticatedVerifiers:approvals});
 assert.equal(r.claim.assessment,'insufficient-independent-evidence');
});
test('rejects fabricated verification indexes and invalid claim identifiers',()=>{
 assert.throws(()=>simulateVerifiedBeliefRevision(memories,{claimId:'Bad ID'}));
 assert.throws(()=>simulateVerifiedBeliefRevision(memories,{claimId:'claim_a',verificationChecks:[check('check_a',10,'verified','reviewer_a')]}));
});
