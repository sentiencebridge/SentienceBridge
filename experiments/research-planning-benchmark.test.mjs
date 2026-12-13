import test from 'node:test';
import assert from 'node:assert/strict';
import {planResearch,estimatedInformationGain,planningState} from './cognitive-research-planner.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
import {runEpisode,runPlanningBenchmark} from './research-planning-benchmark.mjs';
const episodes=makeAcquisitionEpisodes();
test('finite entropy estimates and bounded distinct plans without mutation',()=>{
 for(const ep of episodes){
  const r=runTemporalCycle(emptyTemporalCycle(),{claim:ep.claim,observations:ep.initial,events:ep.initialEvents});
  const ds=ep.options.map(o=>o.descriptor),before=JSON.stringify([ds,r]);
  const p=planResearch(ds,r.state,r.report,4);
  assert.equal(p.sequence.length,2);
  assert.equal(new Set(p.sequence).size,2);
  assert.ok(Number.isFinite(p.estimatedInformationGain)&&Number.isFinite(p.utility));
  assert.equal(planResearch(ds,r.state,r.report,1).horizon,1);
  assert.equal(JSON.stringify([ds,r]),before);
  for(const d of ds)assert.ok(Number.isFinite(estimatedInformationGain(planningState(r.state,r.report),d)));
 }
});
test('hidden grading targets and truth do not affect action choices',()=>{
 for(const ep of episodes.filter((_,i)=>i%12===0)){
  const a=runEpisode(ep,'two-step'),b=runEpisode({...ep,target:'contested',truth:!ep.truth},'two-step');
  assert.deepEqual(a.records.map(r=>r.selection),b.records.map(r=>r.selection));
 }
});
test('full benchmark uses matched seeds and budgets and preserves original control results',()=>{
 const r=runPlanningBenchmark();
 assert.equal(r.runs,1440);
 assert.equal(r.overall.passive.finalCorrect,123);
 assert.equal(r.overall['fixed-priority'].finalCorrect,155);
 assert.equal(r.overall.active.finalCorrect,238);
 for(const row of r.rows){
  assert.equal(row.records.length,5);
  assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  if(row.policy==='two-step')assert.equal(row.records.at(-1).plan.horizon,1);
 }
});
