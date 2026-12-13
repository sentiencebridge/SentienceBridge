import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyCycle,runCycle,inspectCycle} from './integrated-cognitive-cycle.mjs';
const claim={id:'claim_alpha',subject:'Hypothesis',object:'Proposal'};
const memory=(id,stance,source=id,origin)=>({id,source:'synthetic:'+source,text:'Hypothesis '+stance+' proposal.',...(origin?{origin:'synthetic:'+origin}:{})});
const advance=(state,observations=[],grades=[])=>runCycle(state,{claim,observations,grades});
test('unknown -> tentative support -> contest; previous snapshots untouched',()=>{
 const initial=emptyCycle(),frozen=JSON.stringify(initial);
 const a=advance(initial,[memory('mem_a','supports')]);
 const b=advance(a.state,[memory('mem_b','supports')]);
 const c=advance(b.state,[memory('mem_c','contradicts')]);
 assert.equal(JSON.stringify(initial),frozen);
 assert.equal(a.report.claim.assessment,'insufficient-independent-evidence');
 assert.equal(b.report.claim.assessment,'provisionally-supported');
 assert.equal(c.report.claim.assessment,'contested');
 assert.equal(b.state.history.length,2);
 assert.equal(c.state.history.length,3);
 assert.equal(c.state.memory.length,3);
 assert.equal(c.report.claim.contradictions.length,2);
 assert.match(c.report.researchQuestion,/resolves the disagreement/);
 assert.equal(c.report.prediction.samples,0);
 assert.equal(c.report.prediction.assessment,'unknown');
});
test('duplicate origin does not create corroboration; curiosity remains bounded and unique',()=>{
 let state=emptyCycle();
 const a=advance(state,[memory('mem_a','supports','mirror_a','origin_a'),memory('mem_b','supports','mirror_b','origin_a')]);
 assert.equal(a.report.claim.assessment,'insufficient-independent-evidence');
 assert.equal(a.report.claim.provenance.sharedOrigins.length,1);
 state=a.state;
 for(let i=0;i<6;i++){
  const before=state.frontier.length;
  state=advance(state).state;
  assert.ok(state.frontier.length-before<=1);
 }
 assert.equal(new Set(state.frontier).size,state.frontier.length);
 assert.deepEqual(state.searched,[]);
});
test('source claims do not self-grade; delayed external grades change predicted reliability',()=>{
 const a=advance(emptyCycle(),[memory('mem_a','supports')]);
 const b=advance(a.state,[memory('mem_b','supports')],[{cycle:1,expected:'insufficient-independent-evidence',source:'synthetic:grader_a'}]);
 assert.equal(a.report.prediction.estimatedReliability,0.5);
 assert.equal(b.report.prediction.estimatedReliability,2/3);
 assert.equal(b.report.calibration.brier,0.25);
 const c=advance(b.state,[],[{cycle:2,expected:'contested',source:'synthetic:grader_b'}]);
 assert.equal(c.report.prediction.estimatedReliability,0.5);
 assert.equal(c.report.prediction.samples,2);
 assert.equal(c.state.grades[1].correct,false);
 assert.equal(c.state.grades[1].confidence,2/3);
 assert.throws(()=>advance(c.state,[],[{cycle:2,expected:'contested',source:'synthetic:grader_b'}]),/ungraded prior/);
 assert.throws(()=>advance(c.state,[],[{cycle:4,expected:'contested',source:'synthetic:grader_b'}]),/ungraded prior/);
});
test('abstention, modal evidence, and independent opposing evidence',()=>{
 const a=advance(emptyCycle());
 assert.equal(a.report.claim.assessment,'unassessed');
 const b=advance(a.state,[memory('mem_a','may support')]);
 assert.equal(b.report.claim.assessment,'unassessed');
 const c=advance(b.state,[memory('mem_b','contradicts'),memory('mem_c','contradicts')]);
 assert.equal(c.report.claim.assessment,'provisionally-rejected');
});
test('separate claims and identity collision guards',()=>{
 const a=advance(emptyCycle(),[memory('mem_a','supports')]);
 const other={id:'claim_beta',subject:'Method',object:'Outcome'};
 const b=runCycle(a.state,{claim:other,observations:[{id:'mem_b',text:'Method supports outcome.',source:'synthetic:mem_b'}]});
 assert.equal(b.state.claims.length,2);
 assert.equal(b.report.claim.evidence.length,1);
 assert.throws(()=>runCycle(b.state,{claim:{...other,id:claim.id}}),/reassigned/);
 assert.throws(()=>runCycle(b.state,{claim:{...claim,id:'claim_gamma'}}),/already has/);
});
test('reject duplicates, non-synthetic provenance and unauthorized grade fields atomically',()=>{
 const a=advance(emptyCycle(),[memory('mem_a','supports')]);
 const snapshot=JSON.stringify(a.state);
 assert.throws(()=>advance(a.state,[memory('mem_a','supports')]),/Duplicate/);
 assert.throws(()=>advance(a.state,[{id:'mem_b',text:'Hypothesis supports proposal.',source:'https://example.com'}]),/Synthetic/);
 assert.throws(()=>advance(a.state,[],[{cycle:1,expected:'contested',source:'synthetic:grader',confidence:1}]),/Unexpected/);
 assert.equal(JSON.stringify(a.state),snapshot);
});
test('bounded state and honest architecture description',()=>{
 const state=emptyCycle();
 const a=advance(state);
 assert.equal(inspectCycle(a.state).referenceArchitecture.valid,true);
 assert.equal(a.report.architecture.mode,'synthetic-only');
 assert.match(a.report.architecture.note,/not a verified live deployment/);
 assert.throws(()=>advance({...state,cycle:100}),/exhausted/);
 assert.throws(()=>advance(state,Array.from({length:201},(_,i)=>memory('mem_'+i,'supports'))),/limits/);
});
