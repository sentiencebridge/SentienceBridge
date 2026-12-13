import test from 'node:test';
import assert from 'node:assert/strict';
import {makeRobustEvaluation,perturbDescriptors,CONDITIONS} from './relational-robustness-fixtures.mjs';
import {trainRobust,evaluateRobust} from './relational-robustness-benchmark.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeRelationalEvaluation} from './relational-action-evaluation.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('descriptor corruption is deterministic, label blind and leaves all evidence packets unchanged',()=>{
 for(const ep of makeRobustEvaluation())for(const condition of CONDITIONS){
  const a=perturbDescriptors(ep,condition,17),b=perturbDescriptors({...ep,target:'contested',truth:!ep.truth},condition,17);
  assert.deepEqual(a.options,b.options);
  assert.deepEqual(a.options.map(o=>o.payload),ep.options.map(o=>o.payload));
  assert.deepEqual(a.initial,ep.initial);assert.equal(a.target,ep.target);
  assert.equal(a.options.length,8);
  const changed=a.options.filter((o,i)=>o.descriptor.origin!==ep.options[i].descriptor.origin).length;
  assert.equal(changed,condition==='clean'?0:1);
 }
});
test('robust evaluation is separate from previous relational evaluation',()=>{
 const old=makeRelationalEvaluation(),ev=makeRobustEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev)assert.ok(!old.some(o=>o.claim.subject===e.claim.subject||o.id===e.id||o.family===e.family));
});
test('matched clean and augmented training counts, frozen paired budgets, oracle isolation',()=>{
 const {models,traces}=trainRobust(makeAcquisitionEpisodes().slice(0,3)),hash=modelHash(models);
 assert.equal(models.original.grades.length,66);
 assert.equal(models.matched.grades.length,132);
 assert.equal(models.robust.grades.length,132);
 assert.equal(traces.robust.length,traces.matched.length);
 const ev=makeRobustEvaluation().filter((_,i)=>i%12===0),r=evaluateRobust(models,ev);
 assert.equal(r.evalRuns,6*3*3*4);assert.equal(modelHash(models),hash);
 for(const row of r.rows){assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok((row.overrides||0)<=1);}
 for(const o of r.oracle)assert.ok(!o.baseCorrect||o.anyCorrect);
 const altered=evaluateRobust(models,ev.map(e=>({...e,target:'contested',truth:!e.truth})));
 assert.deepEqual(r.rows.map(x=>x.records.map(y=>y.selection)),altered.rows.map(x=>x.records.map(y=>y.selection)));
});
