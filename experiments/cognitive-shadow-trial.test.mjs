import test from 'node:test';
import assert from 'node:assert/strict';
import {shadowPredict,applyGradedFeedback,runShadowTrial} from './cognitive-shadow-trial.mjs';
import {emptySelfModel} from './cognitive-self-model.mjs';
const e=(s,o,i)=>({subject:s,predicate:'supports',object:o,modality:'asserted',evidence:{memoryIndex:i,source:'synthetic:'+i,quote:s+' supports '+o}});
test('shadow adapter consumes evidence graph outputs without mutation',()=>{
 const edges=[e('alpha','beta',1)];
 const p=shadowPredict({edges,start:'alpha',end:'beta'});
 assert.equal(p.answer,'evidence-path');assert.equal(p.readOnly,true);assert.equal(edges.length,1);
 const m=applyGradedFeedback(emptySelfModel(),{id:'task_01',prediction:p,expected:'evidence-path',source:'synthetic:01'});
 assert.equal(m.capabilities.evidence.samples,1);
});
test('separate training and heldout comparison',()=>{
 const tasks=Array.from({length:12},(_,i)=>({id:'case_'+i,edges:i%2?[e('alpha','beta',i)]:[],start:'alpha',end:'beta',expected:i%2?'evidence-path':'no-evidence-path'}));
 const r=runShadowTrial(tasks,6);
 assert.equal(r.trainingCount,6);assert.equal(r.heldoutCount,6);
 assert.equal(r.liveCognitiveLabEvaluated,false);assert.ok(r.treatmentBrier<r.controlBrier);
});
