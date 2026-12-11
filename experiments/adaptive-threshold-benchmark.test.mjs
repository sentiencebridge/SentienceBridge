import test from 'node:test';
import assert from 'node:assert/strict';
import {progressSnapshot,observedProgress,thresholdFor} from './cognitive-adaptive-threshold.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {makeSwitchEvaluation} from './switch-value-evaluation.mjs';
import {trainSwitches,runAdaptiveEpisode,evaluateAdaptive} from './adaptive-threshold-benchmark.mjs';
import {start,advance,runSwitchEpisode} from './switch-value-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('unresolved stagnation lowers threshold while settled assessment retains stricter gate',()=>{
 const a=thresholdFor({context:'conflict|audit',remaining:2,stagnation:0,lastInformative:true});
 const b=thresholdFor({context:'conflict|audit',remaining:2,stagnation:1,lastInformative:false});
 const c=thresholdFor({context:'conflict|audit',remaining:2,stagnation:2,lastInformative:false});
 const d=thresholdFor({context:'settled|audit',remaining:2,stagnation:2,lastInformative:false});
 assert.ok(a.cost+a.margin>b.cost+b.margin);assert.ok(b.cost+b.margin>c.cost+c.margin);
 assert.ok(d.cost+d.margin>a.cost+a.margin);
});
test('progress detects change in evidence without assuming truth, ignores identical snapshots',()=>{
 const ep=makeAdaptiveEvaluation()[0],s=start(ep,7);
 const before=progressSnapshot(s.state,s.report);
 assert.equal(observedProgress(before,structuredClone(before)).informative,false);
 const n=advance(ep,s,'active'),after=progressSnapshot(n.state,n.report);
 const ch=observedProgress(before,after);
 assert.deepEqual(ch.changes,['assessment','votes','audits','excluded'].filter(k=>JSON.stringify(before[k])!==JSON.stringify(after[k])));
 assert.equal(observedProgress(before,{...before,assessment:'contested'}).informative,true);
});
test('new evaluation families and claim IDs distinct from earlier suites',()=>{
 const old=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeStrategyEvaluation(),...makeDynamicEvaluation(),...makeSwitchEvaluation()];
 const ev=makeAdaptiveEvaluation();assert.equal(ev.length,72);
 for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(t=>t.id===e.id||t.family===e.family||t.claim.subject===e.claim.subject||t.claim.id===e.claim.id));}
});
test('frozen paired comparisons, same budget, no target leakage or repeated requests',()=>{
 const {models}=trainSwitches(makeAcquisitionEpisodes().slice(0,12)),before=modelHash(models);
 const ev=makeAdaptiveEvaluation().filter((_,i)=>i%12===0),r=evaluateAdaptive(models,ev);
 assert.equal(r.evalRuns,6*3*14);assert.equal(modelHash(models),before);
 for(const row of r.rows){assert.equal(row.records.length,5);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);if(['adaptive','low-fixed','uncertainty-only'].includes(row.policy))assert.ok(row.switches<=1);}
 for(const e of ev){
  const a=runAdaptiveEpisode(e,'adaptive',{models}),b=runAdaptiveEpisode({...e,target:'contested',truth:!e.truth},'adaptive',{models});
  assert.deepEqual(a.records.map(x=>[x.policy,x.selection,x.decision]),b.records.map(x=>[x.policy,x.selection,x.decision]));
  assert.equal(a.records[1].policy,runSwitchEpisode(e,'static-learned',{models}).records[1].policy);
  for(const mode of ['switch-value','dynamic','static-learned'])assert.deepEqual(runAdaptiveEpisode(e,mode,{models}),runSwitchEpisode(e,mode,{models}));
 }
});
