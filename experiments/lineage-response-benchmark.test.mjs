import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyResponse,observeResponse,freezeResponse,chooseResponse} from './cognitive-lineage-response.mjs';
import {makeResponseEvaluation} from './lineage-response-evaluation.mjs';
import {makeReconciliationEvaluation} from './lineage-reconciliation-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {perturbDescriptors} from './relational-robustness-fixtures.mjs';
import {trainUncertain,trainResponses,runResponse,evaluateResponses} from './lineage-response-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const f={phase:'contested',left:2,kind:'audit',used:0,stagnation:1,linked:1};
test('learned response requires positive measured value and defaults to observation',()=>{
 let m=emptyResponse();
 assert.equal(chooseResponse(freezeResponse(m),f).scope,'none');
 for(let i=0;i<20;i++)for(const scope of ['local','global'])observeResponse(m,{id:'train_'+i+'_'+scope,features:f,scope,delta:scope==='local'?1:-1,grader:'synthetic:external_fixture_grader'});
 m=freezeResponse(m);
 assert.equal(chooseResponse(m,f).scope,'local');
 assert.throws(()=>observeResponse(m,{}),/Invalid/);
});
test('new response suite has separate subjects and structures',()=>{
 const ev=makeResponseEvaluation(),old=makeReconciliationEvaluation();
 assert.equal(ev.length,72);for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));}
});
test('paired response training and frozen evaluation preserve acquisition budget and do not leak target',()=>{
 const {models:base}=trainUncertain(makeAcquisitionEpisodes().slice(0,6));
 const {model,traces,opportunities}=trainResponses(base,makeReconciliationEvaluation().filter((_,i)=>i%12===0));
 const models={...base,response:model},hash=modelHash(models);
 assert.equal(traces.length,opportunities*2);
 for(const t of traces){assert.equal(t.prefix.length+t.base.actions.length,4);assert.equal(t.prefix.length+t.alternative.actions.length,4);}
 const ev=makeResponseEvaluation().filter((_,i)=>i%12===0),r=evaluateResponses(models,ev);
 assert.equal(r.evalRuns,270);assert.equal(modelHash(models),hash);
 for(const row of r.rows){assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok(row.overrides<=1);assert.equal(row.falseCorrections,0);}
 for(const e of ev){
  const ep=perturbDescriptors(e,'mislinked',19),a=runResponse(ep,'contextual-response',{models}),b=runResponse({...ep,target:'contested',truth:!ep.truth},'contextual-response',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision,x.response]),b.records.map(x=>[x.selection,x.decision,x.response]));
  const clean=runResponse(e,'contextual-response',{models}),control=runResponse(e,'observe-only',{models});
  assert.deepEqual(clean.records.map(x=>x.selection),control.records.map(x=>x.selection));
 }
});
