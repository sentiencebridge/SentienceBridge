import test from 'node:test';
import assert from 'node:assert/strict';
import {estimateAvailability,observeAvailability} from './cognitive-assumption-availability.mjs';
import {trainAvailability,evaluateAvailability} from './assumption-availability-benchmark.mjs';
import {makePlanningCases} from './assumption-lookahead-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
test('frozen availability estimates learn channel-specific reliability without observing evaluation outcomes',()=>{
 const m=trainAvailability();
 assert.equal(m.observations,540);
 assert.ok(estimateAvailability(m,'optimistic',.95)<.7);
 assert.ok(estimateAvailability(m,'understated',.35)>.35);
 for(const c of ['direct','optimistic','understated','unknown'])for(const p of [.35,.65,.95]){
  const mean=estimateAvailability(m,c,p),low=estimateAvailability(m,c,p,'conservative');
  assert.ok(low>=0&&low<=mean&&mean<=1);
  assert.equal(estimateAvailability(m,c,p,'declared'),p);
 }
 assert.throws(()=>observeAvailability(m,{channel:'direct',availability:.95,returned:true}),/Invalid/);
});
test('paired evaluation preserves frozen models, bounded costs and conservative belief revisions',()=>{
 const m=trainAvailability(),models=trainRobust(),prior=structuredClone(m);
 const r=evaluateAvailability(models,m,makePlanningCases().filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,54);assert.deepEqual(m,prior);
 for(const row of r.rows){
  assert.ok(row.trace.length<=2);
  assert.equal(new Set(row.trace.map(t=>t.id)).size,row.trace.length);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
 for(const p of r.probabilities)assert.ok(p.predicted>=0&&p.predicted<=1&&p.brier>=0&&p.brier<=1);
});
