import test from 'node:test';
import assert from 'node:assert/strict';
import {inspectVerifiedReasoning} from './cognitive-verified-reasoning-adapter.mjs';
const memories=[
 {text:'Hypothesis supports proposal.',source:'synthetic:a'},
 {text:'Hypothesis supports proposal.',source:'synthetic:b'}
];
const opts={claimId:'claim_hypothesis',claimSubject:'Hypothesis',claimObject:'Proposal'};
const check=(id,memoryIndex,verifier,status='verified')=>({id,memoryIndex,verifier,status,method:'synthetic:manual_review'});
test('adapter exposes workspace, source assessment and gated assessment without mutating inputs',()=>{
 const original=JSON.stringify(memories);
 const r=inspectVerifiedReasoning(memories,opts);
 assert.equal(r.readOnly,true);
 assert.equal(r.workspace.status,'evidence-found');
 assert.equal(r.diagnostic.claim.assessment,'provisionally-supported');
 assert.equal(r.simulation.claim.assessment,'unassessed');
 assert.equal(r.discrepancy.differs,true);
 assert.equal(JSON.stringify(memories),original);
});
test('authenticated reviewer approvals still require two checks per evidence item',()=>{
 const r=inspectVerifiedReasoning(memories,{...opts,authenticatedVerifiers:['reviewer_a','reviewer_b'],verificationChecks:[
  check('check_a',0,'reviewer_a'),check('check_b',0,'reviewer_b'),
  check('check_c',1,'reviewer_a'),check('check_d',1,'reviewer_b')
 ]});
 assert.equal(r.simulation.claim.assessment,'provisionally-supported');
 assert.equal(r.discrepancy.differs,false);
});
test('disputed verification cannot produce a gated update',()=>{
 const r=inspectVerifiedReasoning(memories,{...opts,authenticatedVerifiers:['reviewer_a','reviewer_b'],verificationChecks:[
  check('check_a',0,'reviewer_a'),check('check_b',0,'reviewer_b','refuted')
 ]});
 assert.equal(r.simulation.claim.assessment,'unassessed');
 assert.equal(r.simulation.applied.length,0);
});
test('invalid verification references fail closed',()=>{
 assert.throws(()=>inspectVerifiedReasoning(memories,{...opts,verificationChecks:[check('check_a',9,'reviewer_a')]}));
});
