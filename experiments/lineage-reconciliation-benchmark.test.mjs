import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyLineage,reconcileAcquired,quarantineMenu} from './cognitive-lineage-reconciliation.mjs';
import {makeReconciliationEvaluation} from './lineage-reconciliation-evaluation.mjs';
import {makeUncertainEvaluation} from './uncertain-lineage-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {perturbDescriptors} from './relational-robustness-fixtures.mjs';
import {trainUncertain,runReconciliation,evaluateReconciliation} from './lineage-reconciliation-benchmark.mjs';
import {runUncertain} from './uncertain-lineage-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('acquired packet mismatch corrected without relabeling unacquired leads',()=>{
 const d={id:'a',kind:'report',origin:'synthetic:x',topic:'target'},p={observations:[{origin:'synthetic:y'}],events:[]};
 const l=reconcileAcquired(emptyLineage(),d,p);
 assert.equal(l.records[0].status,'mismatch');assert.equal(l.records[0].corrected,'synthetic:y');
 const menu=[{id:'b',kind:'audit',topic:'target',origin:'synthetic:x'},{id:'c',kind:'report',topic:'target',origin:'synthetic:z'}];
 const q=quarantineMenu(menu,l);
 assert.equal(q[0].lineageStatus,'unknown');assert.equal(q[0].declaredOrigin,'synthetic:x');
 assert.equal(q[1].origin,'synthetic:z');assert.equal(menu[0].origin,'synthetic:x');
 assert.equal(quarantineMenu(menu,l,{scope:'global'})[1].lineageStatus,'unknown');
 assert.throws(()=>reconcileAcquired(l,d,p),/duplicate/);
});
test('missing origin resolved only when unique, conflicting packets remain unresolved',()=>{
 const d={id:'a',kind:'audit',origin:'synthetic:unresolved_descriptor_a',topic:'target'};
 const p={observations:[],events:[{kind:'audit',origin:'synthetic:y'}]};
 const l=reconcileAcquired(emptyLineage(),d,p);
 assert.equal(l.records[0].status,'resolved-missing');
 assert.equal(l.records[0].corrected,'synthetic:y');
 const m=reconcileAcquired(emptyLineage(),d,{...p,events:[...p.events,{kind:'audit',origin:'synthetic:z'}]});
 assert.equal(m.records[0].status,'unresolved');assert.equal(m.records[0].corrected,null);
});
test('separate evaluation and matched frozen control decisions',()=>{
 const ev=makeReconciliationEvaluation(),old=makeUncertainEvaluation();
 assert.equal(ev.length,72);for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));}
 const {models}=trainUncertain(makeAcquisitionEpisodes().slice(0,3)),hash=modelHash(models);
 const subset=ev.filter((_,i)=>i%12===0),r=evaluateReconciliation(models,subset);
 assert.equal(r.evalRuns,324);assert.equal(modelHash(models),hash);
 for(const row of r.rows){assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok((row.overrides||0)<=1);assert.equal(row.falseCorrections,0);}
 for(const e of subset){
  const ep=perturbDescriptors(e,'mislinked',19);
  const a=runReconciliation(ep,'observe-only',{models}),b=runUncertain(ep,'uncertain',{models});
  assert.deepEqual(a.records.map(x=>x.selection),b.records.map(x=>x.selection));
  const c=runReconciliation(ep,'local-reconciliation',{models}),d=runReconciliation({...ep,target:'contested',truth:!ep.truth},'local-reconciliation',{models});
  assert.deepEqual(c.records.map(x=>[x.selection,x.decision,x.lineage]),d.records.map(x=>[x.selection,x.decision,x.lineage]));
  assert.equal(c.ledger.records.length,4);
 }
});
