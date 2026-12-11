import test from 'node:test';
import assert from 'node:assert/strict';
import {initialState,cognitiveCycle} from './cognitive-cycle.mjs';
const claim={id:'claim_a',subject:'Hypothesis',object:'Proposal'};
const observation=(id,stance,origin=id)=>({id,text:'Hypothesis '+stance+' proposal.',source:'synthetic:'+id,origin:'synthetic:'+origin});
test('isolated cycles revise beliefs, retain history and learn from prior external feedback',()=>{
 const s0=initialState();
 const a=cognitiveCycle(s0,{claims:[claim],observations:[observation('obs_a','supports')]});
 assert.equal(a.record.predictions[0].assessment,'insufficient-independent-evidence');
 assert.equal(a.record.predictions[0].reliability.samples,0);
 assert.equal(a.state.frontier.length,1);
 const b=cognitiveCycle(a.state,{observations:[observation('obs_b','supports')],grades:[{cycle:1,claimId:'claim_a',expected:'insufficient-independent-evidence',source:'synthetic:grader'}]});
 assert.equal(b.record.predictions[0].assessment,'provisionally-supported');
 assert.equal(b.record.predictions[0].reliability.estimatedReliability,2/3);
 const c=cognitiveCycle(b.state,{observations:[observation('obs_c','contradicts')],grades:[{cycle:2,claimId:'claim_a',expected:'contested',source:'synthetic:grader'}]});
 assert.equal(c.record.predictions[0].assessment,'contested');
 assert.equal(c.record.predictions[0].reliability.estimatedReliability,0.5);
 assert.deepEqual(c.state.history.map(h=>h.predictions[0].assessment),['insufficient-independent-evidence','provisionally-supported','contested']);
 assert.equal(s0.cycle,0);assert.equal(a.state.memory.length,1);
 assert.ok(c.record.architecture.inactiveComponents.includes('Genesis'));
 assert.ok(c.state.frontier.length<=3);
 c.record.predictions[0].assessment='tampered';
 assert.equal(c.state.history[2].predictions[0].assessment,'contested');
});
test('shared origins and modal statements do not manufacture support',()=>{
 const a=cognitiveCycle(initialState(),{claims:[claim],observations:[observation('obs_a','supports','origin_a'),observation('obs_b','supports','origin_a'),observation('obs_c','may support')]});
 assert.equal(a.record.predictions[0].assessment,'insufficient-independent-evidence');
});
test('reject duplicate observations, repeated grades, current-cycle grading and non-synthetic sources',()=>{
 const a=cognitiveCycle(initialState(),{claims:[claim],observations:[observation('obs_a','supports')]});
 assert.throws(()=>cognitiveCycle(a.state,{observations:[observation('obs_a','supports')]}));
 assert.throws(()=>cognitiveCycle(a.state,{observations:[{...observation('obs_b','supports'),source:'https://example.org'}]}));
 const grade={cycle:1,claimId:'claim_a',expected:'insufficient-independent-evidence',source:'synthetic:grader'};
 const b=cognitiveCycle(a.state,{grades:[grade]});
 assert.throws(()=>cognitiveCycle(b.state,{grades:[grade]}));
 assert.throws(()=>cognitiveCycle(a.state,{grades:[{...grade,cycle:2}]}));
 assert.equal(a.state.selfModel.observations.length,0);
});
test('no evidence produces abstention and at most one queued question per cycle',()=>{
 const a=cognitiveCycle(initialState(),{claims:[claim,{id:'claim_b',subject:'Theory',object:'Outcome'}]});
 assert.ok(a.record.predictions.every(p=>p.assessment==='unassessed'));
 assert.equal(a.state.frontier.length,1);
 const b=cognitiveCycle(a.state);
 assert.equal(b.state.frontier.length,1);
});
