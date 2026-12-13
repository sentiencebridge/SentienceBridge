import test from 'node:test';
import assert from 'node:assert/strict';
import {makeTasks,gradePrediction,summarize,compare} from './self-model-benchmark.mjs';
test('60 tasks split into baseline and evaluation with no overlapping subjects',()=>{
 const tasks=makeTasks();assert.equal(tasks.length,60);assert.equal(tasks.filter(t=>t.group==='baseline').length,30);assert.equal(tasks.filter(t=>t.group==='evaluation').length,30);assert.equal(new Set(tasks.map(t=>t.subject)).size,60);
});
test('balanced supported unsupported and conflicting cases',()=>{
 const tasks=makeTasks();for(const type of ['supported','unsupported','conflict'])assert.equal(tasks.filter(t=>t.type===type).length,20);
});
test('scores correct predictions and calibration',()=>{
 const t=makeTasks()[0];assert.deepEqual(gradePrediction(t,{answer:'supported',confidence:1}),{id:t.id,group:t.group,correct:true,confidence:1,brier:0});
 assert.equal(gradePrediction(t,{answer:'unsupported',confidence:1}).brier,1);
 assert.throws(()=>gradePrediction(t,{answer:'supported',confidence:2}),RangeError);
});
test('reports baseline and evaluation without inventing outcomes',()=>{
 assert.equal(compare([],[]).accuracyChange,null);
 const tasks=makeTasks(),a=[gradePrediction(tasks[0],{answer:'supported',confidence:1})],b=[gradePrediction(tasks[30],{answer:'unsupported',confidence:1})];
 assert.equal(summarize(a).accuracy,1);assert.equal(compare(a,b).accuracyChange,-1);
});
