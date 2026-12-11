import test from 'node:test';
import assert from 'node:assert/strict';
import {runShiftStudy} from './cognitive-self-model-shift.mjs';
test('feedback-calibrated self-model is not guaranteed to outperform frozen control under shift',()=>{
 const r=runShiftStudy();
 assert.equal(r.liveCognitiveLabEvaluated,false);
 assert.equal(r.control.count,20);assert.equal(r.treatment.count,20);
 assert.ok(r.treatment.brier>r.control.brier,'shifted self-model should be worse than neutral control');
 assert.ok(r.learnedConfidence>0.8);
});
