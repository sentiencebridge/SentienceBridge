import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyStrategyModel,observeStrategy,freezeStrategy} from './cognitive-strategy-self-model.mjs';
import {emptySwitchModel,addSwitchGrade,freezeSwitch,decideSwitch} from './cognitive-switch-value.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {makeSwitchEvaluation} from './switch-value-evaluation.mjs';
import {trainSwitches,evaluateSwitches,runSwitchEpisode} from './switch-value-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
const outcome=correct=>({correct,falseCommitment:false,unsupportedCommitment:false});
test('positive paired gain supports switching; cost and limit prevent unnecessary changes',()=>{
 let m=emptySwitchModel(),s=emptyStrategyModel();
 for(let i=0;i<20;i++){
  m=addSwitchGrade(m,{id:'train_'+i,context:'conflict|audit',remaining:2,incumbent:'active',alternative:'hybrid-two',stay:outcome(false),change:outcome(i<3),grader:'synthetic:external_fixture_grader'});
  s=observeStrategy(s,{id:'train_'+i,context:'conflict|audit',policy:'active',correct:true,falseCommitment:false,unsupportedCommitment:false,firstCorrect:1,budget:4,grader:'synthetic:external_fixture_grader'});
 }
 m=freezeSwitch(m);s=freezeStrategy(s);
 const d=decideSwitch(m,s,'conflict|audit',2,'active',0,{cost:0});
 assert.equal(d.policy,'hybrid-two');
 assert.equal(decideSwitch(m,s,'conflict|audit',2,'active',0,{cost:.2}).policy,'active');
 assert.equal(decideSwitch(m,s,'conflict|audit',2,'active',1,{cost:0}).policy,'active');
 assert.throws(()=>addSwitchGrade(m,{}),/trainable/);
});
test('duplicate grades and extra hidden fields rejected',()=>{
 const g={id:'train_a',context:'gap|reports',remaining:2,incumbent:'active',alternative:'one-step',stay:outcome(true),change:outcome(true),grader:'synthetic:external_fixture_grader'};
 const m=addSwitchGrade(emptySwitchModel(),g);
 assert.throws(()=>addSwitchGrade(m,g),/Duplicate/);
 assert.throws(()=>addSwitchGrade(m,{...g,id:'train_b',truth:true}),/Invalid/);
});
test('evaluation subjects and structural family names distinct from previous suites',()=>{
 const old=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeStrategyEvaluation(),...makeDynamicEvaluation()];
 const ev=makeSwitchEvaluation();assert.equal(ev.length,72);
 for(const e of ev){assert.equal(e.options.length,8);assert.ok(!old.some(t=>t.id===e.id||t.family===e.family||t.claim.subject===e.claim.subject||t.claim.id===e.claim.id));}
});
test('paired branch training and frozen evaluation preserve budgets and hidden target isolation',()=>{
 const train=makeAcquisitionEpisodes().slice(0,12),{models,traces}=trainSwitches(train);
 assert.equal(models.switch.grades.length,12*2*3*4);
 assert.equal(traces.length,models.switch.grades.length);
 assert.ok(traces.some(t=>new Set(t.prefix.map(x=>x.policy)).size>1));
 for(const t of traces){assert.equal(t.prefix.length+t.stay.actions.length,4);assert.equal(t.prefix.length+t.change.actions.length,4);}
 const before=modelHash(models),ev=makeSwitchEvaluation().filter((_,i)=>i%12===0),r=evaluateSwitches(models,ev);
 assert.equal(r.evalRuns,6*3*11);assert.equal(modelHash(models),before);
 for(const row of r.rows){assert.equal(row.records.length,5);assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);if(['switch-value','zero-cost'].includes(row.policy))assert.ok(row.switches<=1);}
 for(const e of ev){const a=runSwitchEpisode(e,'switch-value',{models}),b=runSwitchEpisode({...e,target:'contested',truth:!e.truth},'switch-value',{models});assert.deepEqual(a.records.map(x=>[x.policy,x.selection]),b.records.map(x=>[x.policy,x.selection]));assert.equal(a.records[1].policy,runSwitchEpisode(e,'static-learned',{models}).records[1].policy);}
});
