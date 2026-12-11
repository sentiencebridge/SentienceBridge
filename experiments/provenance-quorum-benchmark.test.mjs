import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveDispute} from './cognitive-provenance-quorum.mjs';
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
import {makeQuorumEvaluation,perturbQuorum,CONDITIONS} from './provenance-quorum-evaluation.mjs';
import {makeDisputePlanningEvaluation} from './dispute-planning-evaluation.mjs';
import {makeAttestationEvaluation,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,runQuorum,evaluateQuorum} from './provenance-quorum-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const ledger=addAttestation(emptyAttestations(),{reportId:'mem_a',witnesses:[{id:'registry-a',origin:'synthetic:a'},{id:'registry-b',origin:'synthetic:b'}]},{trustedWitnesses:TRUSTED_WITNESSES});
const receipt=(id,origin)=>({reportId:'mem_a',witnesses:[{id,origin}]});
test('quorum requires three distinct registries; original disputed receipts preserved',()=>{
 const prior=structuredClone(ledger);
 for(const r of [{reportId:'mem_a',witnesses:[]},receipt('registry-a','synthetic:a'),receipt('registry-c','synthetic:c'),receipt('other','synthetic:a'),receipt('registry-a','synthetic:b')]){
  const l=resolveDispute(ledger,r);assert.equal(l.records[0].status,'disputed');assert.equal(l.records[0].origin,null);
 }
 const l=resolveDispute(ledger,receipt('registry-c','synthetic:a'));
 assert.equal(l.records[0].origin,'synthetic:a');assert.equal(l.records[0].resolution.status,'quorum');
 assert.deepEqual(l.records[0].witnesses.slice(0,2),prior.records[0].witnesses);assert.deepEqual(ledger,prior);
 assert.throws(()=>resolveDispute(l,receipt('registry-c','synthetic:a')),/unresolved/);
 // Two faulty witnesses can agree on the wrong identity; quorum is conditional.
 assert.equal(resolveDispute(ledger,receipt('registry-c','synthetic:b')).records[0].origin,'synthetic:b');
});
test('separate fixture families and third-witness alternatives',()=>{
 const ev=makeQuorumEvaluation(),old=makeDisputePlanningEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.equal(e.options.length,10);assert.equal(e.options.filter(o=>o.receipt).length,2);
  assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));
  for(const c of CONDITIONS){const x=perturbQuorum(e,c);assert.equal(x.target,e.target);assert.equal(x.options.length,10);}
 }
});
test('budget and evidence preservation, no resolver before observed dispute, evaluation frozen',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 const ev=makeQuorumEvaluation().filter((_,i)=>i%12===0),r=evaluateQuorum(models,ev);
 assert.equal(r.evalRuns,270);assert.equal(hash,modelHash(models));
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.resolutions<=1&&row.overrides<=1);
  for(const rec of row.records.filter(x=>x.selection?.kind==='resolution')){
   assert.ok(row.records.some(x=>x.request<rec.request&&x.attestation?.status==='disputed'&&x.attestation.reportId===rec.selection.reportId));
   assert.equal(row.rawHistory[rec.request-1].observations.length,0);
  }
  if(row.condition!=='disputed-colluding')assert.equal(row.falseQuorum,0);
  if(row.condition==='disputed-unavailable')assert.equal(row.quorumCorrections,0);
 }
 for(const e of ev){
  const ep=perturbQuorum(e,'disputed-honest'),a=runQuorum(ep,'sensitive-resolve',{models}),b=runQuorum({...ep,target:'contested',truth:!ep.truth},'sensitive-resolve',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.planning]),b.records.map(x=>[x.selection,x.decision,x.planning]));
 }
});
