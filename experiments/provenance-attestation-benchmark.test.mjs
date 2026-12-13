import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyAttestations,addAttestation,correctedObservation,verificationScore} from './cognitive-provenance-attestation.mjs';
import {makeAttestationEvaluation,perturbProvenance,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,runAttestation,evaluateAttestations} from './provenance-attestation-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const trustedWitnesses=TRUSTED_WITNESSES;
test('two distinct designated witnesses required; duplicates and conflict do not verify',()=>{
 const m={id:'mem_a',origin:'synthetic:z',source:'synthetic:publisher'};
 const a={id:'registry-a',origin:'synthetic:a'},b={id:'registry-b',origin:'synthetic:a'};
 for(const witnesses of [[a,a],[a,{id:'self',origin:'synthetic:a'}],[a,{...b,origin:'synthetic:b'}]]){
  const l=addAttestation(emptyAttestations(),{reportId:m.id,witnesses},{trustedWitnesses});
  assert.notEqual(l.records[0].status,'verified');assert.deepEqual(correctedObservation(m,l),m);
 }
 const l=addAttestation(emptyAttestations(),{reportId:m.id,witnesses:[a,b]},{trustedWitnesses});
 assert.equal(l.records[0].status,'verified');assert.equal(correctedObservation(m,l).origin,'synthetic:a');assert.equal(m.origin,'synthetic:z');
 assert.throws(()=>addAttestation(l,{reportId:m.id,witnesses:[a,b]},{trustedWitnesses}),/duplicate/);
});
test('forged descriptor and acquired packet agree while independent receipts remain distinct',()=>{
 for(const e of makeAttestationEvaluation()){
  const x=perturbProvenance(e,'forged'),d=perturbProvenance(e,'forged-disputed');
  const original=e.options.find(o=>o.payload?.observations.some(m=>m.id===e.forgedId));
  const forged=x.options.find(o=>o.descriptor.id===original.descriptor.id);
  assert.notEqual(original.descriptor.origin,forged.descriptor.origin);
  assert.equal(forged.descriptor.origin,forged.payload.observations[0].origin);
  assert.deepEqual(x.options.filter(o=>o.attestation),e.options.filter(o=>o.attestation));
  const disputed=d.options.find(o=>o.attestation?.reportId===e.forgedId);
  assert.notEqual(disputed.attestation.witnesses[0].origin,disputed.attestation.witnesses[1].origin);
  assert.equal(x.target,e.target);assert.equal(x.options.length,8);
 }
});
test('verification spends a request, never accesses an unacquired report and keeps raw history',()=>{
 const {models}=trainUncertain(makeAcquisitionEpisodes().slice(0,3)),hash=modelHash(models);
 const ev=makeAttestationEvaluation().filter((_,i)=>i%12===0);
 const r=evaluateAttestations(models,ev);
 assert.equal(r.evalRuns,216);assert.equal(modelHash(models),hash);
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.overrides<=1);assert.equal(row.falseVerified,0);
  for(const rec of row.records.filter(x=>x.attestation)){
   assert.ok(rec.checkFeatures.acquired);assert.equal(row.rawHistory[rec.request-1].observations.length,0);
  }
  if(row.condition==='forged-disputed')assert.equal(row.corrected,0);
 }
 for(const e of ev){
  const ep=perturbProvenance(e,'forged'),a=runAttestation(ep,'risk-check',{models}),b=runAttestation({...ep,target:'contested',truth:!ep.truth},'risk-check',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.attestation]),b.records.map(x=>[x.selection,x.decision,x.attestation]));
 }
});
