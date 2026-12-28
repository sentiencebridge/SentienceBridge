import test from 'node:test';
import assert from 'node:assert/strict';
import {scoreClaimPredictions,compareClaimPredictions} from './cognitive-integrated-evaluation.mjs';
test('reports accuracy and risky unsupported assertions without assuming improvement',()=>{
 const control=[{id:'case_a',expected:'unassessed',predicted:'provisionally-supported'},{id:'case_b',expected:'contested',predicted:'contested'}];
 const candidate=[{id:'case_a',expected:'unassessed',predicted:'unassessed'},{id:'case_b',expected:'contested',predicted:'contested'}];
 const report=compareClaimPredictions(control,candidate);
 assert.equal(report.control.accuracy,0.5);
 assert.equal(report.candidate.accuracy,1);
 assert.equal(report.accuracyDelta,0.5);
 assert.equal(report.control.unsafeAssertionRate,0.5);
 assert.equal(report.candidate.unsafeAssertionRate,0);
});
test('rejects label mismatch, missing cases and duplicate IDs',()=>{
 assert.throws(()=>scoreClaimPredictions([{id:'case_a',expected:'unassessed',predicted:'unassessed'},{id:'case_a',expected:'unassessed',predicted:'unassessed'}]));
 assert.throws(()=>compareClaimPredictions([{id:'case_a',expected:'unassessed',predicted:'unassessed'}],[{id:'case_b',expected:'unassessed',predicted:'unassessed'}]));
 assert.throws(()=>compareClaimPredictions([{id:'case_a',expected:'unassessed',predicted:'unassessed'}],[{id:'case_a',expected:'contested',predicted:'contested'}]));
});
