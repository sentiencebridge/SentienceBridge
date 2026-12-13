import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyActionModel,recordActionGrade,freezeAction,chooseAction,actionFeatures} from './cognitive-action-value.mjs';
import {makeActionEvaluation} from './action-value-evaluation.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {makeSwitchEvaluation} from './switch-value-evaluation.mjs';
import {makeAdaptiveEvaluation} from './adaptive-threshold-evaluation.mjs';
import {trainActions,trainSwitches,runActionEpisode,evaluateActions} from './action-value-benchmark.mjs';
import {runAdaptiveEpisode} from './adaptive-threshold-benchmark.mjs';
import {start} from './switch-value-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const outcome=correct=>({correct,falseCommitment:false,unsupportedCommitment:false});
test('positive paired action return enables one override, identical classes cannot be distinguished',()=>{
 let m=emptyActionModel();
 const features={phase:'gap',shape:'single',left:2,stagnation:1,classes:[{id:'a',type:'report-new'},{id:'b',type:'audit-current'},{id:'c',type:'report-new'}]};
 for(let i=0;i<16;i++)recordActionGrade(m,{id:'train_'+i,features,baseId:'a',altId:'b',base:outcome(false),alternative:outcome(true),grader:'synthetic:external_fixture_grader'});
 m=freezeAction(m);
 assert.equal(chooseAction(m,features,'a',0).id,'b');
 assert.equal(chooseAction(m,features,'a',1).id,'a');
 assert.equal(chooseAction(m,features,'a',0).estimates.find(x=>x.id==='c').estimatedGain,0);
 assert.throws(()=>recordActionGrade(m,{}),/trainable/);
});
test('features use evidence state, never hidden fixture target or grade',()=>{
 const ep=makeActionEvaluation()[0],a=start(ep,7),b=start({...ep,target:'contested',truth:!ep.truth},7);
 assert.deepEqual(actionFeatures(a.remaining,a.state,a.report,4),actionFeatures(b.remaining,b.state,b.report,4));
});
test('new evaluation subject, claim id and family distinct from all previous suites',()=>{
 const old=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeStrategyEvaluation(),...makeDynamicEvaluation(),...makeSwitchEvaluation(),...makeAdaptiveEvaluation()];
 const ev=makeActionEvaluation();assert.equal(ev.length,72);
 for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(t=>t.id===e.id||t.family===e.family||t.claim.subject===e.claim.subject||t.claim.id===e.claim.id));}
});
test('paired branches share budget, frozen models and existing controls remain unchanged',()=>{
 const train=makeAcquisitionEpisodes().slice(0,6),{models:old}=trainSwitches(train),{model,traces}=trainActions(train),models={...old,action:model};
 assert.equal(traces.length,6*22);
 for(const t of traces){assert.equal(t.prefix.length+t.base.length,4);assert.equal(t.prefix.length+t.alternative.length,4);assert.notEqual(t.base[0],t.alternative[0]);}
 const before=modelHash(models),ev=makeActionEvaluation().filter((_,i)=>i%12===0),r=evaluateActions(models,ev);
 assert.equal(r.evalRuns,6*3*16);assert.equal(modelHash(models),before);
 for(const row of r.rows){assert.equal(row.records.length,5);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);assert.ok((row.overrides||0)<=1);}
 for(const e of ev){
  const a=runActionEpisode(e,'action-context',{models}),b=runActionEpisode({...e,target:'contested',truth:!e.truth},'action-context',{models});
  assert.deepEqual(a.records.map(x=>[x.selection,x.decision]),b.records.map(x=>[x.selection,x.decision]));
  for(const mode of ['adaptive','dynamic','static-learned','active'])assert.deepEqual(runActionEpisode(e,mode,{models}),runAdaptiveEpisode(e,mode,{models}));
 }
});
