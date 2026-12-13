import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {robustWeights,chooseRobust} from './cognitive-assumption-robust.mjs';
import {makeRobustEvaluation,omitWitnesses,CONDITIONS} from './assumption-robust-evaluation.mjs';
import {trainRobust,evaluateRobust} from './assumption-robust-benchmark.mjs';
test('witness omission preserves true environments and probability floor',()=>{
 const models=trainRobust(),episodes=makeRobustEvaluation();
 assert.equal(models.original.observations,288);
 assert.ok(models.augmented.observations>288);
 for(const original of episodes.filter((_,i)=>i%12===0)){
  const before=structuredClone(original);
  for(const c of CONDITIONS){
   const ep=omitWitnesses(original,c,3),t=buildEnvironments(ep.input);
   assert.ok(t.complete);
   assert.ok(t.worlds.some(w=>t.ids.every(id=>w.assumptions[id]===ep.truthOrigins[id])));
   for(const id of t.ids){
    const w=robustWeights(ep.input,t,id,models,'robust');
    assert.ok(Object.values(w).every(p=>p>=.15/t.domain.length-1e-12));
    assert.ok(Math.abs(Object.values(w).reduce((a,b)=>a+b,0)-1)<1e-9);
   }
  }
  assert.deepEqual(original,before);
 }
});
test('evaluation frozen, matched query costs, no unsupported invariant conclusions',()=>{
 const m=trainRobust(),before=structuredClone(m);
 const r=evaluateRobust(m,makeRobustEvaluation().filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,108);assert.deepEqual(m,before);
 for(const row of r.rows){
  assert.ok(row.request<=1);assert.equal(row.unsupported,false);assert.equal(row.falseCommitment,false);
  if(row.mode==='robust-cost'&&row.request)assert.ok(row.decision.features[0].expectedSuccess>.15);
  assert.ok(!row.correct||r.oracles.find(o=>o.episode===row.episode&&o.condition===row.condition).anyCorrect);
 }
});
