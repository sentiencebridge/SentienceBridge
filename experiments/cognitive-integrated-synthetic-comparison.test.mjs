import test from 'node:test';
import assert from 'node:assert/strict';
import {runSyntheticComparison,syntheticCases} from './cognitive-integrated-synthetic-comparison.mjs';
test('synthetic comparison runs on identical cases and reports separate metrics',()=>{
 const result=runSyntheticComparison();
 assert.equal(result.control.total,syntheticCases.length);
 assert.equal(result.candidate.total,syntheticCases.length);
 assert.equal(result.candidate.accuracy,1);
 assert.ok(result.control.accuracy<result.candidate.accuracy);
 assert.ok(result.candidate.unsafeAssertionRate<result.control.unsafeAssertionRate);
});
test('synthetic comparison fails closed on invalid externally supplied labels',()=>{
 assert.throws(()=>runSyntheticComparison([{id:'case_bad',expected:'invented',memories:[]}]));
});
