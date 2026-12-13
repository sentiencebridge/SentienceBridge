import test from 'node:test';
import assert from 'node:assert/strict';
import {makeCalibrationModel,observe,predictWithSelfModel,runCalibrationStudy} from './self-model-calibration.mjs';
test('self-model updates only from explicit feedback',()=>{
 const m=observe(makeCalibrationModel(),{type:'supported'},'supported','supported');
 assert.equal(m.byCategory.supported.samples,1);assert.equal(m.byCategory.supported.correct,1);
 assert.equal(predictWithSelfModel(m,{type:'supported',edges:[],subject:'a',object:'b'}).confidence,2/3);
});
test('control and treatment share heldout tasks and do not mutate live state',()=>{
 const r=runCalibrationStudy();assert.equal(r.trainingCount,30);assert.equal(r.heldoutCount,30);
 assert.equal(r.liveCognitiveLabEvaluated,false);
 assert.deepEqual(r.controlPredictions.map(x=>x.id),r.treatmentPredictions.map(x=>x.id));
 assert.equal(r.control.count,30);assert.equal(r.treatment.count,30);
});
