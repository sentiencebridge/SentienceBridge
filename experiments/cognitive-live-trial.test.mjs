import test from 'node:test';
import assert from 'node:assert/strict';
import {evaluateGradedOutcomes} from './cognitive-live-trial.mjs';
test('chronological split and external outcome grading work without live access',()=>{
 const rows=Array.from({length:12},(_,i)=>({id:'task_'+i,capability:'evidence',correct:i%3!==0}));
 const result=evaluateGradedOutcomes(rows,{trainingCount:6});
 assert.equal(result.trainingCount,6);assert.equal(result.heldoutCount,6);
 assert.equal(result.liveInferencePerformed,false);
 assert.ok(Number.isFinite(result.treatmentBrier));
});
test('rejects ungraded, duplicate, and text-bearing inputs',()=>{
 const rows=Array.from({length:8},(_,i)=>({id:'task_'+i,capability:'evidence',correct:true}));
 assert.throws(()=>evaluateGradedOutcomes(rows.map((r,i)=>i===0?{...r,correct:'yes'}:r),{trainingCount:4}));
 assert.throws(()=>evaluateGradedOutcomes(rows.map((r,i)=>i===1?{...r,id:'task_0'}:r),{trainingCount:4}));
 assert.throws(()=>evaluateGradedOutcomes(rows.map((r,i)=>i===1?{...r,rawAnswer:'private text'}:r),{trainingCount:4}));
});
