import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyCheckModel,observeCheck,freezeCheck,chooseCheck} from './cognitive-verification-value.mjs';
import {makeVerificationEvaluation} from './verification-value-evaluation.mjs';
import {makeAttestationEvaluation,perturbProvenance} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,runVerification,evaluateVerification} from './verification-value-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const f={left:2,assessment:'contested',shared:true,excluded:false,active:true,acquired:true,checked:false,age:'acquired',auditCount:'0',sameOriginCount:'1'};
test('positive contextual verification value, default to ordinary acquisition, never check unavailable reports',()=>{
 const m=emptyCheckModel();
 assert.equal(chooseCheck(freezeCheck(m),[{id:'a',features:f}]).id,null);
 for(let i=0;i<24;i++)observeCheck(m,{id:'train_'+i,features:f,delta:1,grader:'synthetic:external_fixture_grader'});
 const frozen=freezeCheck(m);
 assert.equal(chooseCheck(frozen,[{id:'b',features:{...f,acquired:false}},{id:'a',features:f}]).id,'a');
 assert.throws(()=>observeCheck(frozen,{}),/Invalid/);
});
test('separate scenarios, multiple check targets and immutable evidence truth',()=>{
 const ev=makeVerificationEvaluation(),old=makeAttestationEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));
  assert.equal(e.options.length,8);assert.equal(e.options.filter(o=>o.attestation).length,2);
  const x=perturbProvenance(e,'forged-disputed');
  assert.equal(x.target,e.target);
  const a=x.options.find(o=>o.attestation?.reportId===e.forgedId);
  assert.notEqual(a.attestation.witnesses[0].origin,a.attestation.witnesses[1].origin);
 }
});
test('paired branches, one check maximum, frozen model and target isolation',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model,traces}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 assert.ok(traces.length>0);
 for(const t of traces){
  assert.equal(t.prefix.length+t.base.actions.length,4);assert.equal(t.prefix.length+t.alternative.actions.length,4);
  assert.equal(t.alternative.actions[0],t.candidate);assert.notEqual(t.base.actions[0],t.candidate);
 }
 const ev=makeVerificationEvaluation().filter((_,i)=>i%12===0),r=evaluateVerification(models,ev);
 assert.equal(r.evalRuns,324);assert.equal(modelHash(models),hash);
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.overrides<=1);assert.equal(row.falseVerified,0);
  if(row.condition==='forged-disputed')assert.equal(row.corrected,0);
 }
 for(const o of r.oracle)assert.ok(!o.baseCorrect||o.anyCorrect);
 for(const e of ev){
  const ep=perturbProvenance(e,'forged'),a=runVerification(ep,'contextual-value',{models}),b=runVerification({...ep,target:'contested',truth:!ep.truth},'contextual-value',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.checkDecision]),b.records.map(x=>[x.selection,x.decision,x.checkDecision]));
 }
});
