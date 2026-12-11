import test from 'node:test';
import assert from 'node:assert/strict';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {hybridPlan} from './cognitive-hybrid-planner.mjs';
import {runEpisode,runHybridBenchmark} from './hybrid-planner-benchmark.mjs';
import {emptyTemporalCycle,runTemporalCycle} from './cognitive-temporal-cycle.mjs';
const eps=makeAcquisitionEpisodes();
test('hybrid prioritizes available corrections to active evidence',()=>{
 const ep=eps.find(x=>x.family==='corrected-evidence');
 const r=runTemporalCycle(emptyTemporalCycle(),{claim:ep.claim,observations:ep.initial,events:ep.initialEvents});
 const ds=ep.options.map(o=>o.descriptor),before=JSON.stringify([ds,r]);
 const p=hybridPlan(ds,r.state,r.report,4);
 assert.equal(p.reason,'check-current-evidence-lifecycle');
 assert.equal(ds.find(d=>d.id===p.id).kind,'revision');
 assert.equal(JSON.stringify([ds,r]),before);
});
test('hybrid tests unchecked evidence even when a claim looks settled',()=>{
 const ep=eps.find(x=>x.family==='false-consensus');
 const r=runEpisode(ep,'hybrid-two');
 assert.equal(r.records[1].plan.reason,'challenge-current-source-reliability');
 assert.equal(r.records[1].selection.kind,'audit');
 assert.equal(r.records[2].selection.kind,'audit');
 assert.equal(r.records.at(-1).plan.horizon,1);
});
test('stress validity result leaves record current; target and truth do not affect choices',()=>{
 const es=makeHybridStressEpisodes();assert.equal(es.length,60);
 for(const ep of es.slice(0,12)){
  const a=runEpisode(ep,'hybrid-two'),b=runEpisode({...ep,target:'contested',truth:!ep.truth},'hybrid-two');
  assert.deepEqual(a.records.map(r=>r.selection),b.records.map(r=>r.selection));
  assert.equal(ep.options.length,8);
 }
});
test('frozen controls exactly reproduce prior counts, hybrid plans respect budgets',()=>{
 const r=runHybridBenchmark();
 assert.equal(r.runs,2016);
 for(const [k,n] of Object.entries({passive:123,'fixed-priority':155,active:238,'one-step':175,'two-step':191}))assert.equal(r.overall[k].finalCorrect,n);
 for(const row of r.rows){
  assert.equal(row.records.length,5);
  assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  if(row.policy.startsWith('hybrid'))for(const x of row.records.slice(1))assert.ok(x.plan.eligibleFirstActions.includes(x.selection.id));
 }
});
