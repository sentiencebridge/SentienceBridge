import test from 'node:test';
import assert from 'node:assert/strict';
import {makeEpisodes,FAMILIES} from './integrated-cycle-benchmark-fixtures.mjs';
import {runBenchmark} from './integrated-cycle-benchmark.mjs';
const episodes=makeEpisodes();
const report=runBenchmark(episodes);
test('fixed balanced scenarios, distinct ids and six cycles each',()=>{
 assert.equal(episodes.length,80);
 assert.equal(new Set(episodes.map(e=>e.id)).size,80);
 for(const f of FAMILIES){
  const es=episodes.filter(e=>e.family===f);
  assert.equal(es.length,10);
  assert.ok(es.every(e=>e.steps.length===6));
  assert.equal(es.filter(e=>e.steps.at(-1).truth===true).length,5);
 }
});
test('determinism and immutable fixture inputs',()=>{
 const before=JSON.stringify(episodes);
 assert.deepEqual(runBenchmark(episodes),report);
 assert.equal(JSON.stringify(episodes),before);
});
test('matched accumulated observations and frozen control',()=>{
 assert.equal(report.cycles,480);
 assert.equal(report.decisionDisagreements,0);
 assert.equal(report.overall.control.brier,0.25);
 for(const r of report.records){
  assert.equal(r.control.confidence,0.5);
  assert.equal(r.integrated.priorGrades,r.cycle-1);
  const e=episodes.find(e=>e.id===r.episode);
  assert.equal(r.evidenceCount,e.steps.slice(0,r.cycle).reduce((n,s)=>n+s.observations.length,0));
 }
});
test('current grade is not visible until a later cycle',()=>{
 const e=structuredClone(episodes[0]);
 const first=runBenchmark([e]);
 e.steps[0].expected='contested';
 const second=runBenchmark([e]);
 assert.equal(first.records[0].integrated.assessment,second.records[0].integrated.assessment);
 assert.equal(first.records[0].integrated.confidence,second.records[0].integrated.confidence);
 assert.notEqual(first.records[1].integrated.confidence,second.records[1].integrated.confidence);
});
test('knowledge gaps and declared mirrors cannot manufacture decisive evidence',()=>{
 for(const r of report.records.filter(r=>r.family==='knowledge-gap'||(r.family==='shared-origin'&&r.cycle<5))){
  assert.equal(r.integrated.decisive,false);
  assert.equal(r.integrated.correct,true);
 }
});
test('benchmark preserves failures rather than grading the architecture against itself',()=>{
 assert.ok(report.byFamily['false-consensus'].integrated.falseCommitments>0);
 assert.ok(report.byFamily['condition-shift'].integrated.accuracy<1);
 assert.ok(report.byFamily['unreliable-minority'].integrated.accuracy<1);
 assert.ok(report.overall.integrated.accuracy<1);
});
test('question proposals are bounded and do not cause acquisition',()=>{
 assert.ok(report.overall.integrated.questions>0);
 assert.equal(report.overall.control.questions,0);
 for(const e of episodes){
  const qs=report.records.filter(r=>r.episode===e.id).map(r=>r.integrated.question).filter(Boolean);
  assert.equal(qs.length,new Set(qs).size);
  assert.ok(qs.length<=6);
 }
});
