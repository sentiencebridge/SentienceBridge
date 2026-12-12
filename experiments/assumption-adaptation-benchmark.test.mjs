import test from 'node:test';
import assert from 'node:assert/strict';
import {trainAvailability} from './assumption-availability-benchmark.mjs';
import {emptyAdaptation,predictAdaptive,observeAdaptive} from './cognitive-assumption-adaptation.mjs';
import {evaluateAdaptation} from './assumption-adaptation-benchmark.mjs';
import {makePlanningCases} from './assumption-lookahead-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
test('recent observations reverse obsolete estimates faster than cumulative history',()=>{
 const base=trainAvailability(),before=structuredClone(base),a={channel:'optimistic',availability:.65};
 const cumulative=emptyAdaptation(),recent=emptyAdaptation();
 for(let i=0;i<40;i++){
  observeAdaptive(base,cumulative,a,false,'cumulative');
  observeAdaptive(base,recent,a,false,'recent');
 }
 for(let i=0;i<12;i++){
  observeAdaptive(base,cumulative,a,true,'cumulative');
  observeAdaptive(base,recent,a,true,'recent');
 }
 assert.ok(predictAdaptive(base,recent,a.channel,a.availability,'recent')>predictAdaptive(base,cumulative,a.channel,a.availability,'cumulative'));
 assert.deepEqual(base,before);
 assert.equal(recent.observations,52);
 assert.equal(predictAdaptive(base,recent,a.channel,a.availability,'declared'),.65);
});
test('adaptation consumes only attempted queries in chronological matched streams',()=>{
 const base=trainAvailability(),models=trainRobust(),prior=structuredClone(base);
 const r=evaluateAdaptation(models,base,makePlanningCases().filter((_,i)=>i%12===0),{repeats:1});
 assert.equal(r.evalRuns,120);
 assert.deepEqual(base,prior);
 for(const [mode,state] of Object.entries(r.finalStates)){
  const attempted=r.rows.filter(x=>x.mode===mode).reduce((n,x)=>n+x.trace.length,0);
  assert.equal(state.observations,['declared','frozen'].includes(mode)?0:attempted);
 }
 for(const row of r.rows){
  assert.ok(row.trace.length<=2);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
 for(const p of r.probabilities)assert.ok(p.predicted>=0&&p.predicted<=1);
});
