import test from 'node:test';
import assert from 'node:assert/strict';
import {makeRelationalEvaluation} from './relational-action-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {makeSwitchEvaluation} from './switch-value-evaluation.mjs';
import {start} from './switch-value-benchmark.mjs';
import {relationalFeatures,emptyRelational,observeRelational,freezeRelational,chooseRelational} from './cognitive-relational-action.mjs';
import {trainRelational,trainActions,trainSwitches,runRelational,evaluateRelational,oracleDiagnostic} from './relational-action-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('linked and unlinked unseen audits distinguishable without payload',()=>{
 const ep=makeRelationalEvaluation()[0],s=start(ep,5),f=relationalFeatures(s.remaining,s.state,s.report,4);
 const linked=f.classes.find(x=>x.type==='audit-unseen'&&x.detail.includes('report-linked'));
 const unlinked=f.classes.find(x=>x.type==='audit-unseen'&&x.detail.includes('no-report'));
 assert.ok(linked?.eligible);assert.equal(unlinked?.eligible,false);
 assert.notEqual(linked.detail,unlinked.detail);
 const copy=start({...ep,target:'contested',truth:!ep.truth},5);
 assert.deepEqual(f,relationalFeatures(copy.remaining,copy.state,copy.report,4));
});
test('paired data can favor linked leads and cannot distinguish identical signatures',()=>{
 const f={phase:'gap',shape:'single',left:3,stagnation:1,classes:[{id:'a',type:'report-new',detail:'report-new:no-audit:no-vote',eligible:true},{id:'b',type:'audit-unseen',detail:'audit-unseen:no-vote:report-linked:0',eligible:true},{id:'c',type:'audit-unseen',detail:'audit-unseen:no-vote:no-report:0',eligible:false},{id:'d',type:'report-new',detail:'report-new:no-audit:no-vote',eligible:true}]};
 const outcome=correct=>({correct,falseCommitment:false,unsupportedCommitment:false});
 let m=emptyRelational();
 for(let i=0;i<16;i++)for(const id of ['b','c'])observeRelational(m,{id:'train_'+i+'_'+id,features:f,baseId:'a',altId:id,base:outcome(false),alternative:outcome(true),grader:'synthetic:external_fixture_grader'});
 m=freezeRelational(m);
 assert.equal(chooseRelational(m,f,'a',0).id,'b');
 assert.equal(chooseRelational(m,f,'a',1).id,'a');
 assert.equal(chooseRelational(m,f,'a',0).estimates.find(x=>x.id==='d').estimatedGain,0);
});
test('evaluation families, subjects and ids disjoint from earlier suites',()=>{
 const old=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeStrategyEvaluation(),...makeDynamicEvaluation(),...makeSwitchEvaluation(),...makeAdaptiveEvaluation(),...makeActionEvaluation()];
 const ev=makeRelationalEvaluation();assert.equal(ev.length,72);
 for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(t=>t.id===e.id||t.family===e.family||t.claim.subject===e.claim.subject||t.claim.id===e.claim.id));}
});
test('matched branches, fixed models, hidden-target isolation and offline oracle',()=>{
 const training=makeAcquisitionEpisodes().slice(0,6);
 const {models:controls}=trainSwitches(training),{model:action}=trainActions(training),{coarse,relational,traces}=trainRelational(training);
 const models={...controls,action,coarse,relational},before=modelHash(models);
 assert.equal(traces.length,132);assert.equal(coarse.grades.length,relational.grades.length);
 for(const t of traces){assert.equal(t.prefix.length+t.base.length,4);assert.equal(t.prefix.length+t.alternative.length,4);assert.notEqual(t.base[0],t.alternative[0]);}
 const ev=makeRelationalEvaluation().filter((_,i)=>i%12===0),r=evaluateRelational(models,ev);
 assert.equal(r.evalRuns,198);assert.equal(modelHash(models),before);
 for(const row of r.rows){assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok((row.overrides||0)<=1);}
 for(const e of ev){
  const a=runRelational(e,'relational',{models}),b=runRelational({...e,target:'contested',truth:!e.truth},'relational',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision]),b.records.map(x=>[x.selection,x.decision]));
  const o=oracleDiagnostic(e,1);assert.ok(!o.baseCorrect||o.anyCorrect);
 }
});
