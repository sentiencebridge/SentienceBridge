import test from 'node:test';
import assert from 'node:assert/strict';
import {emptySelfModel,addObservation,predictReliability} from './cognitive-self-model.mjs';
test('updates reliability and retains auditable revisions without mutating input',()=>{
 const first=emptySelfModel(),second=addObservation(first,{id:'trial_01',capability:'evidence',outcome:'success',source:'synthetic:01'});
 assert.equal(first.observations.length,0);assert.equal(second.capabilities.evidence.estimatedReliability,2/3);
 const third=addObservation(second,{id:'trial_02',capability:'evidence',outcome:'failure',source:'synthetic:02'});
 assert.equal(third.capabilities.evidence.estimatedReliability,0.5);
 assert.equal(third.revisionHistory.length,2);assert.equal(third.revisionHistory[1].previous,'relative-strength');
});
test('rejects duplicate and ungrounded observations',()=>{
 const m=addObservation(emptySelfModel(),{id:'trial_01',capability:'evidence',outcome:'success',source:'synthetic:01'});
 assert.throws(()=>addObservation(m,{id:'trial_01',capability:'evidence',outcome:'failure',source:'synthetic:02'}));
 assert.throws(()=>addObservation(m,{id:'trial_03',capability:'evidence',outcome:'success',source:''}));
});
test('unknown capability remains explicitly unknown',()=>{
 const p=predictReliability(emptySelfModel(),'novel_task');assert.equal(p.estimatedReliability,0.5);assert.equal(p.assessment,'unknown');
});
