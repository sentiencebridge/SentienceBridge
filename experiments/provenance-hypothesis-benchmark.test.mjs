import test from 'node:test';
import assert from 'node:assert/strict';
import {hypothesizeIdentity,hypothesisView} from './cognitive-provenance-hypothesis.mjs';
import {emptyAttestations,addAttestation,correctedObservation} from './cognitive-provenance-attestation.mjs';
import {makeHypothesisEvaluation,perturbHypothesis,CONDITIONS} from './provenance-hypothesis-evaluation.mjs';
import {makeDependencyEvaluation} from './provenance-dependency-evaluation.mjs';
import {makeAttestationEvaluation,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,runHypothesis,evaluateHypothesis} from './provenance-hypothesis-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const ledger=addAttestation(emptyAttestations(),{reportId:'mem_a',witnesses:[{id:'registry-a',origin:'synthetic:a'},{id:'registry-b',origin:'synthetic:b'}]},{trustedWitnesses:TRUSTED_WITNESSES});
const receipt={reportId:'mem_a',witnesses:[{id:'registry-c',origin:'synthetic:b'}]};
const directory={provider:'synthetic:dependency_directory',entries:['a','b','c'].map(x=>({registry:'registry-'+x,domain:'domain_'+x}))};
test('hypothetical identity never changes the persistent corrected observation',()=>{
 const before=structuredClone(ledger),h=hypothesizeIdentity(ledger,receipt,directory);
 assert.equal(h.records[0].status,'disputed');assert.equal(h.records[0].origin,null);
 assert.equal(h.records[0].resolution.status,'hypothesis');
 const observation={id:'mem_a',origin:'synthetic:a'};
 assert.deepEqual(correctedObservation(observation,h),observation);
 assert.equal(correctedObservation(observation,hypothesisView(h)).origin,'synthetic:b');
 assert.equal(h.records[0].status,'disputed');assert.deepEqual(ledger,before);
 const rejected=hypothesizeIdentity(ledger,receipt,null);
 assert.equal(rejected.records[0].resolution.status,'unresolved');
 assert.equal(hypothesisView(rejected).records[0].status,'disputed');
});
test('separate scenario identities and preserved menu budget',()=>{
 const ev=makeHypothesisEvaluation(),old=makeDependencyEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.equal(e.options.length,10);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));
  for(const c of CONDITIONS)assert.equal(perturbHypothesis(e,c).target,e.target);
 }
});
test('hypotheses are not promoted; frozen evaluation and target-independent actions',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 const ev=makeHypothesisEvaluation().filter((_,i)=>i%12===0),r=evaluateHypothesis(models,ev);
 assert.equal(r.evalRuns,576);assert.equal(hash,modelHash(models));
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.resolutions<=1&&row.overrides<=1);
  if(row.policy.startsWith('hypothesis-')){
   assert.equal(row.falseQuorum,0);assert.equal(row.quorumCorrections,0);
   for(const entry of row.ledger.records.filter(x=>x.resolution?.status==='hypothesis')){
    assert.equal(entry.status,'disputed');assert.equal(entry.origin,null);
   }
  }
  for(const rec of row.records.filter(x=>x.planning?.proposalPlanning)){
   assert.equal(row.policy,'hypothesis-plan');
   assert.ok(row.records.some(x=>x.request<rec.request&&x.attestation?.resolution?.status==='hypothesis'));
  }
 }
 for(const e of ev){
  const ep=perturbHypothesis(e,'disputed-hidden-collusion'),a=runHypothesis(ep,'hypothesis-plan',{models}),b=runHypothesis({...ep,target:'contested',truth:!ep.truth},'hypothesis-plan',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.attestation]),b.records.map(x=>[x.selection,x.decision,x.attestation]));
 }
});
