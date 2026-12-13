import test from 'node:test';
import assert from 'node:assert/strict';
import {runSelfModelEvaluation} from './cognitive-self-model-evaluation.mjs';
test('compares identical heldout cases against frozen control',()=>{
 const r=runSelfModelEvaluation();assert.equal(r.trainingCount,30);assert.equal(r.heldoutCount,30);assert.equal(r.modelRevisions,30);
 assert.deepEqual(r.controlPredictions.map(x=>x.id),r.treatmentPredictions.map(x=>x.id));
 assert.equal(r.liveCognitiveLabEvaluated,false);
 assert.ok(r.control.brier>=0&&r.treatment.brier>=0);
});
