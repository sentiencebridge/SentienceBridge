import test from 'node:test';
import assert from 'node:assert/strict';
import {start} from './switch-value-benchmark.mjs';
import {makeUncertainEvaluation} from './uncertain-lineage-evaluation.mjs';
import {perturbDescriptors,makeRobustEvaluation} from './relational-robustness-fixtures.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {uncertainFeatures} from './cognitive-uncertain-lineage.mjs';
import {trainUncertain,evaluateUncertain,runUncertain} from './uncertain-lineage-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('unknown lineage permits possible links without asserting recovered source identity',()=>{
 const ep=makeUncertainEvaluation()[0],s=start(ep,5);
 const report=s.remaining.find(d=>d.kind==='report'&&d.origin==='synthetic:b');
 const audit=s.remaining.find(d=>d.kind==='audit'&&d.origin==='synthetic:b');
 const ds=s.remaining.map(d=>d.id===report.id?{...d,origin:'synthetic:unresolved_descriptor_'+d.id}:d);
 const f=uncertainFeatures(ds,s.state,s.report,4);
 assert.equal(f.unknownCount,1);
 assert.ok(f.classes.find(c=>c.id===audit.id).couldLink);
 assert.equal(f.classes.find(c=>c.id===audit.id).eligible,true);
 assert.equal(uncertainFeatures(ds,s.state,s.report,4,0,{softGate:false}).classes.find(c=>c.id===audit.id).eligible,false);
 assert.equal(ds.find(d=>d.id===report.id).origin,'synthetic:unresolved_descriptor_'+report.id);
});
test('clean representations never relax eligibility without unknown lineage',()=>{
 const s=start(makeUncertainEvaluation()[0],8),a=uncertainFeatures(s.remaining,s.state,s.report,4),b=uncertainFeatures(s.remaining,s.state,s.report,4,0,{softGate:false});
 assert.equal(a.unknownCount,0);
 assert.deepEqual(a.classes.map(c=>c.eligible),b.classes.map(c=>c.eligible));
});
test('new evaluation scenarios and matched frozen branches, hidden target isolation',()=>{
 const ev=makeUncertainEvaluation(),old=makeRobustEvaluation();
 assert.equal(ev.length,72);for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(o=>o.id===e.id||o.family===e.family||o.claim.subject===e.claim.subject));}
 const {models,traces}=trainUncertain(makeAcquisitionEpisodes().slice(0,3)),hash=modelHash(models);
 assert.equal(models.robust.grades.length,132);assert.equal(models.uncertain.grades.length,132);assert.equal(traces.length,132);
 const r=evaluateUncertain(models,ev.filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,270);assert.equal(modelHash(models),hash);
 for(const row of r.rows){assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok((row.overrides||0)<=1);}
 for(const e of ev.filter((_,i)=>i%12===0)){
  const ep=perturbDescriptors(e,'missing-link',13),a=runUncertain(ep,'uncertain',{models}),b=runUncertain({...ep,target:'contested',truth:!ep.truth},'uncertain',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision]),b.records.map(x=>[x.selection,x.decision]));
 }
});
