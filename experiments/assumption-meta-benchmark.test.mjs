import test from 'node:test';
import assert from 'node:assert/strict';
import {trainAvailability} from './assumption-availability-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {makePlanningCases} from './assumption-lookahead-benchmark.mjs';
import {emptyMeta,expertForecast,observeMeta,EXPERTS} from './cognitive-assumption-meta.mjs';
import {evaluateMeta} from './assumption-meta-benchmark.mjs';
test('meta forecasts are normalized and score experts before updating them',()=>{
 const base=trainAvailability(),state=emptyMeta(),prior=structuredClone(base),a={channel:'optimistic',availability:.65};
 const initial=expertForecast(base,state,a.channel,a.availability,'meta-channel');
 assert.ok(Math.abs(initial.weights.reduce((s,w)=>s+w,0)-1)<1e-9);
 observeMeta(base,state,a,true,'meta-channel');
 assert.deepEqual(state.losses.optimistic,initial.predictions.map(p=>(p-1)**2));
 for(let i=0;i<30;i++)observeMeta(base,state,a,true,'meta-channel');
 const f=expertForecast(base,state,a.channel,a.availability,'meta-channel');
 assert.ok(f.weights.every(w=>w>=.1/EXPERTS.length));
 assert.ok(f.prediction>=0&&f.prediction<=1);
 assert.deepEqual(expertForecast(base,state,'direct',.65,'meta-channel').weights,initial.weights);
 assert.deepEqual(base,prior);
});
test('meta policies learn only attempted outcomes and preserve bounded reasoning',()=>{
 const base=trainAvailability(),models=trainRobust(),prior=structuredClone(base);
 const r=evaluateMeta(models,base,makePlanningCases().filter((_,i)=>i%12===0),{repeats:1});
 assert.equal(r.evalRuns,180);
 assert.deepEqual(base,prior);
 for(const [mode,state] of Object.entries(r.finalStates)){
  const attempted=r.rows.filter(x=>x.mode===mode).reduce((n,x)=>n+x.trace.length,0);
  assert.equal(state.observations,['declared','frozen'].includes(mode)?0:attempted);
  if(mode.startsWith('meta-'))for(const e of ['cumulative','recent','recent-blend'])assert.equal(state.experts[e].observations,attempted);
 }
 for(const row of r.rows){
  assert.ok(row.trace.length<=2);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
 for(const p of r.probabilities)assert.ok(p.predicted>=0&&p.predicted<=1);
});
