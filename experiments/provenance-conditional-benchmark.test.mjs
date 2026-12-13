import test from 'node:test';
import assert from 'node:assert/strict';
import {assessProvenance} from './cognitive-provenance-conditional.mjs';
import {emptyAttestations,addAttestation} from './cognitive-provenance-attestation.mjs';
import {makeConditionalEvaluation} from './provenance-conditional-evaluation.mjs';
import {makeVerificationEvaluation} from './verification-value-evaluation.mjs';
import {makeAttestationEvaluation,perturbProvenance,TRUSTED_WITNESSES} from './provenance-attestation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {trainUncertain,trainVerification,evaluateConditional,finalView} from './provenance-conditional-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const mem=(id,origin)=>({id,source:'synthetic:'+id,origin:'synthetic:'+origin,text:'Amber supports the model.'});
const claim={id:'conditional_test',subject:'Amber',object:'Model'};
const ledger=addAttestation(emptyAttestations(),{reportId:'mem_b',witnesses:[{id:'registry-a',origin:'synthetic:b'},{id:'registry-b',origin:'synthetic:a'}]},{trustedWitnesses:TRUSTED_WITNESSES});
const input={claim,initial:[mem('mem_a','a'),mem('mem_b','b')],initialEvents:[],history:[],ledger,trustedWitnesses:TRUSTED_WITNESSES};
test('disputed source does not become a verified identity; conditional disagreement abstains',()=>{
 const before=structuredClone(input),r=assessProvenance(input);
 assert.equal(r.raw,'provisionally-supported');assert.equal(r.assessment,'provenance-undetermined');
 assert.equal(r.abstained,true);assert.ok(r.worlds.some(w=>w.assessment==='insufficient-independent-evidence'));
 assert.equal(ledger.records[0].origin,null);assert.deepEqual(input,before);
 assert.equal(assessProvenance(input,{limit:1}).reason,'world-limit');
});
test('redundant independent evidence supports invariant conclusion despite disputed report',()=>{
 const x={...input,initial:[...input.initial,mem('mem_c','c')]};
 const r=assessProvenance(x);
 assert.equal(r.reason,'invariant-across-conditional-origins');assert.equal(r.assessment,'provisionally-supported');
 assert.equal(r.abstained,false);assert.equal(assessProvenance(x,{mode:'withhold'}).assessment,r.assessment);
});
test('separate evaluation, frozen models and identical final-stage histories',()=>{
 const ep=makeConditionalEvaluation(),old=makeVerificationEvaluation();
 assert.equal(ep.length,72);
 for(const e of ep){assert.equal(e.options.length,8);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));}
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,3));
 const {model}=trainVerification(base,makeAttestationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,verification:model},hash=modelHash(models);
 const ev=ep.filter((_,i)=>i%12===0),r=evaluateConditional(models,ev);
 assert.equal(r.evalRuns,216);assert.equal(modelHash(models),hash);
 for(const row of r.rows){
  assert.equal(row.rawHistory.length,4);assert.equal(row.falseVerified,0);
  if(row.policy==='no-check')continue;
  const raw=r.rows.find(x=>x.policy==='raw'&&x.episode===row.episode&&x.seed===row.seed&&x.condition===row.condition);
  assert.deepEqual(row.rawHistory,raw.rawHistory);assert.deepEqual(row.ledger,raw.ledger);
  assert.deepEqual(row.records,raw.records);
  if(row.policy==='raw')assert.equal(row.view.assessment,row.records.at(-1).assessment);
  if(!row.view.disputed)assert.equal(row.view.assessment,raw.view.assessment);
  if(row.policy==='consensus'&&row.view.disputed&&row.view.worlds.length)assert.ok(row.trueOriginCovered);
  if(row.view.abstained)assert.equal(row.finalCorrect,false);
 }
 const row=r.rows.find(x=>x.policy==='raw'&&x.condition==='forged-disputed');
 const original=ev.find(e=>e.id===row.episode),e=perturbProvenance(original,row.condition);
 assert.deepEqual(finalView(e,row,'consensus').view,finalView({...e,target:'contested',truth:!e.truth},row,'consensus').view);
});
