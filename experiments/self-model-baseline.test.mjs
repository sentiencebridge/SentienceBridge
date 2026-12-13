import test from 'node:test';
import assert from 'node:assert/strict';
import {makeTasks} from './self-model-benchmark.mjs';
import {baselinePrediction,runBaseline} from './self-model-baseline.mjs';
test('baseline identifies each synthetic evidence category',()=>{
 for(const task of makeTasks())assert.equal(baselinePrediction(task).answer,task.expected);
});
test('baseline reports 30 scored predictions with explicit provenance',()=>{
 const r=runBaseline();assert.equal(r.metrics.count,30);assert.equal(r.metrics.accuracy,1);assert.ok(Math.abs(r.metrics.brier-0.04)<1e-9);assert.equal(r.synthetic,true);assert.equal(r.results.length,30);
});
