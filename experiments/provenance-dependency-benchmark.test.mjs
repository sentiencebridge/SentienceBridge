import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveIndependentDispute} from './cognitive-provenance-dependency.mjs';
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
import {makeDependencyEvaluation,perturbDependency,CONDITIONS} from './provenance-dependency-evaluation.mjs';
import {makeQuorumEvaluation} from './provenance-quorum-evaluation.mjs';
import {makeAttestationEvaluation,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,runDependency,evaluateDependency} from './provenance-dependency-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const ledger=addAttestation(emptyAttestations(),{reportId:'mem_a',witnesses:[{id:'registry-a',origin:'synthetic:a'},{id:'registry-b',origin:'synthetic:b'}]},{trustedWitnesses:TRUSTED_WITNESSES});
const receipt={reportId:'mem_a',witnesses:[{id:'registry-c',origin:'synthetic:b'}]};
const directory=(domains)=>({provider:'synthetic:dependency_directory',entries:domains.map((domain,i)=>({registry:'registry-'+'abc'[i],domain}))});
test('domain dependence rejects false independence but cannot detect hidden collusion',()=>{
 const before=structuredClone(ledger);
 const shared=resolveIndependentDispute(ledger,receipt,directory(['domain_a','domain_b','domain_b']));
 assert.equal(shared.records[0].status,'disputed');assert.equal(shared.records[0].origin,null);
 assert.equal(shared.records[0].resolution.proposedQuorum,'synthetic:b');
 const independent=resolveIndependentDispute(ledger,receipt,directory(['domain_a','domain_b','domain_c']));
 assert.equal(independent.records[0].origin,'synthetic:b');
 for(const d of [null,directory(['domain_a','domain_b']),{...directory(['domain_a','domain_b','domain_c']),provider:'synthetic:self_declared'}]){
  assert.equal(resolveIndependentDispute(ledger,receipt,d).records[0].status,'disputed');
 }
 assert.deepEqual(ledger,before);
});
test('independent fixture families and identical observable honest and hidden dependency metadata',()=>{
 const ev=makeDependencyEvaluation(),old=makeQuorumEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.equal(e.options.length,10);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));
  const find=(c)=>perturbDependency(e,c).options.find(o=>o.receipt?.reportId===e.forgedId);
  assert.deepEqual(find('disputed-hidden-collusion').directory,find('disputed-honest').directory);
  assert.equal(find('disputed-shared-collusion').directory.entries[1].domain,find('disputed-shared-collusion').directory.entries[2].domain);
 }
});
test('matched budgets, conditional controls and frozen evaluation',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 const ev=makeDependencyEvaluation().filter((_,i)=>i%12===0),r=evaluateDependency(models,ev);
 assert.equal(r.evalRuns,432);assert.equal(hash,modelHash(models));
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(row.checks<=1&&row.resolutions<=1&&row.overrides<=1);
  if(row.policy==='dependency-resolve'&&row.condition==='disputed-shared-collusion')assert.equal(row.falseQuorum,0);
  if(row.policy==='dependency-resolve'&&['disputed-missing-directory','disputed-honest-shared','disputed-unavailable'].includes(row.condition))assert.equal(row.quorumCorrections,0);
  if(row.policy==='dependency-resolve'){
   const raw=r.rows.find(x=>x.policy==='sensitive-resolve'&&x.episode===row.episode&&x.seed===row.seed&&x.condition===row.condition);
   const i=row.records.findIndex(x=>x.selection?.kind==='resolution');
   assert.equal(i,raw.records.findIndex(x=>x.selection?.kind==='resolution'));
   assert.deepEqual(row.records.slice(0,i<0?5:i+1).map(x=>x.selection),raw.records.slice(0,i<0?5:i+1).map(x=>x.selection));
  }
 }
 for(const e of ev){
  const ep=perturbDependency(e,'disputed-shared-collusion'),a=runDependency(ep,'dependency-resolve',{models}),b=runDependency({...ep,target:'contested',truth:!ep.truth},'dependency-resolve',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.attestation]),b.records.map(x=>[x.selection,x.decision,x.attestation]));
 }
});
