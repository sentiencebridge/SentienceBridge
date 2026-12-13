import test from 'node:test';
import assert from 'node:assert/strict';
import {makeDisputePlanningEvaluation} from './dispute-planning-evaluation.mjs';
import {makeConditionalEvaluation} from './provenance-conditional-evaluation.mjs';
import {makeAttestationEvaluation,perturbProvenance} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,runDisputePlanning,evaluateDisputePlanning} from './dispute-planning-benchmark.mjs';
import {runVerification} from './verification-value-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('new scenarios keep valid menus and immutable grading labels',()=>{
 const ev=makeDisputePlanningEvaluation(),old=makeConditionalEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.equal(e.options.length,8);assert.equal(e.options.filter(o=>o.attestation).length,2);
  assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));
  const x=perturbProvenance(e,'forged-disputed');
  assert.equal(x.target,e.target);
  const a=x.options.find(o=>o.attestation?.reportId===e.forgedId);
  assert.notEqual(a.attestation.witnesses[0].origin,a.attestation.witnesses[1].origin);
 }
});
test('dispute planning preserves budget, frozen models, raw controls and target isolation',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 const ev=makeDisputePlanningEvaluation().filter((_,i)=>i%12===0),r=evaluateDisputePlanning(models,ev);
 assert.equal(r.evalRuns,162);assert.equal(modelHash(models),hash);
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.overrides<=1);
  for(const rec of row.records.filter(x=>x.planning?.restricted))assert.ok(row.records.some(x=>x.request<rec.request&&x.attestation?.status==='disputed'));
  if(row.condition!=='forged-disputed'){
   const raw=r.rows.find(x=>x.policy==='raw-planning'&&x.episode===row.episode&&x.seed===row.seed&&x.condition===row.condition);
   assert.deepEqual(row.rawHistory,raw.rawHistory);
  }
 }
 for(const e of ev){
  const ep=perturbProvenance(e,'forged-disputed'),a=runDisputePlanning(ep,'withhold-planning',{models}),b=runDisputePlanning({...ep,target:'contested',truth:!ep.truth},'withhold-planning',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.planning]),b.records.map(x=>[x.selection,x.decision,x.planning]));
  const raw=runDisputePlanning(ep,'raw-planning',{models}),control=runVerification(ep,'contextual-value',{models});
  assert.deepEqual(raw.records.map(x=>x.selection),control.records.map(x=>x.selection));
  assert.deepEqual(raw.rawHistory,control.rawHistory);
 }
 for(const o of r.oracle)assert.ok(!o.baseCorrect||o.anyCorrect);
});
