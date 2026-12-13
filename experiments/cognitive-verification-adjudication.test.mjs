import test from 'node:test';
import assert from 'node:assert/strict';
import {adjudicateVerification} from './cognitive-verification-adjudication.mjs';
const check=(memoryIndex,verifier,status)=>({memoryIndex,verifier,status});
test('two distinct verifier labels can corroborate or challenge',()=>{
 assert.equal(adjudicateVerification([check(0,'a','verified'),check(0,'b','verified')])[0].status,'corroborated');
 assert.equal(adjudicateVerification([check(0,'a','refuted'),check(0,'b','refuted')])[0].status,'challenged');
});
test('conflicting checks stay disputed and duplicate verifier votes do not inflate confidence',()=>{
 assert.equal(adjudicateVerification([check(0,'a','verified'),check(0,'b','refuted')])[0].status,'disputed');
 assert.equal(adjudicateVerification([check(0,'a','verified'),check(0,'a','verified')])[0].status,'insufficient-verification');
 assert.equal(adjudicateVerification([check(0,'a','verified'),check(0,'a','refuted')])[0].status,'insufficient-verification');
});
test('inconclusive checks cannot be promoted to verification',()=>{
 assert.equal(adjudicateVerification([check(0,'a','inconclusive'),check(0,'b','verified')])[0].status,'insufficient-verification');
});
