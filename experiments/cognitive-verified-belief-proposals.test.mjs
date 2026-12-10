import test from 'node:test';
import assert from 'node:assert/strict';
import {proposeVerifiedBeliefUpdates} from './cognitive-verified-belief-proposals.mjs';
const evidence=[{verifiers:['reviewer_a','reviewer_b']}];
test('fails closed when external verifier authentication is missing',()=>{
 const r=proposeVerifiedBeliefUpdates({evidence,adjudications:[{memoryIndex:0,status:'corroborated'}]});
 assert.equal(r[0].eligible,false);
 assert.equal(r[0].proposal,'hold-for-review');
});
test('externally approved verifier identities can only produce proposals',()=>{
 const r=proposeVerifiedBeliefUpdates({evidence,authenticatedVerifiers:['reviewer_a','reviewer_b'],adjudications:[{memoryIndex:0,status:'corroborated'}]});
 assert.equal(r[0].proposal,'consider-support');
 assert.equal(r[0].eligible,true);
});
test('disputes and insufficient verification cannot trigger proposals',()=>{
 for(const status of ['disputed','insufficient-verification']){
  const r=proposeVerifiedBeliefUpdates({evidence,authenticatedVerifiers:['reviewer_a','reviewer_b'],adjudications:[{memoryIndex:0,status}]});
  assert.equal(r[0].eligible,false);
  assert.equal(r[0].proposal,'hold-for-review');
 }
});
test('rejects invalid evidence references',()=>{
 assert.throws(()=>proposeVerifiedBeliefUpdates({evidence,adjudications:[{memoryIndex:2,status:'corroborated'}]}));
});
