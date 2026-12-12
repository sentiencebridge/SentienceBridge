import test from 'node:test';
import assert from 'node:assert/strict';
import {emptyStrategyModel,observeStrategy,freezeStrategy} from './cognitive-strategy-self-model.mjs';
import {emptyDynamicModel,addCompletedTrajectory,freezeDynamic,chooseDynamic} from './cognitive-dynamic-strategy.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {makeDynamicEvaluation} from './dynamic-strategy-evaluation.mjs';
import {runEpisode} from './hybrid-planner-benchmark.mjs';
import {trainDynamic,evaluateDynamic,runDynamicEpisode} from './dynamic-strategy-benchmark.mjs';
import {modelHash} from './strategy-selection-benchmark.mjs';
test('selector changes strategy after observable context change, not before',()=>{
 let d=emptyDynamicModel(),s=emptyStrategyModel();
 for(let i=0;i<20;i++)for(const policy of ['active','hybrid-two']){
  const common={id:'train_'+i+'_'+policy,policy,correct:policy==='hybrid-two',falseCommitment:false,unsupportedCommitment:false,grader:'synthetic:external_fixture_grader'};
  d=addCompletedTrajectory(d,{...common,contexts:['gap|reports','conflict|audit','conflict|audit','gap|reports']});
  s=observeStrategy(s,{...common,correct:policy==='active',context:'gap|reports',firstCorrect:2,budget:4});
 }
 d=freezeDynamic(d);s=freezeStrategy(s);
 const initial=chooseDynamic(d,s,'gap|reports',4);
 assert.equal(initial.policy,'active');
 const later=chooseDynamic(d,s,'conflict|audit',3,initial.policy);
 assert.equal(later.policy,'hybrid-two');assert.ok(later.switched);
 assert.throws(()=>addCompletedTrajectory(d,{}),/trainable/);
});
test('reject duplicate or malformed completed grades',()=>{
 const g={id:'train_a',policy:'active',contexts:Array(4).fill('gap|reports'),correct:true,falseCommitment:false,unsupportedCommitment:false,grader:'synthetic:external_fixture_grader'};
 const m=addCompletedTrajectory(emptyDynamicModel(),g);
 assert.throws(()=>addCompletedTrajectory(m,g),/Duplicate/);
 assert.throws(()=>addCompletedTrajectory(m,{...g,id:'train_b',truth:true}),/Invalid/);
});
test('new evaluation subjects, IDs and families disjoint from earlier suites',()=>{
 const old=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes(),...makeStrategyEvaluation()];
 const ev=makeDynamicEvaluation();
 assert.equal(ev.length,72);
 for(const e of ev){
  assert.equal(e.options.length,8);
  assert.ok(!old.some(t=>t.id===e.id||t.family===e.family||t.claim.subject===e.claim.subject||t.claim.id===e.claim.id));
 }
});
test('fixed strategy actions remain identical to prior runner',()=>{
 for(const ep of makeDynamicEvaluation().filter((_,i)=>i%12===0))for(const policy of ['active','two-step','hybrid-two']){
  const a=runEpisode(ep,policy,{seed:29}),b=runDynamicEpisode(ep,policy,{seed:29});
  assert.deepEqual(a.records.map(r=>[r.selection,r.assessment]),b.records.map(r=>[r.selection,r.assessment]));
 }
});
test('frozen training model, matched budgets, hidden target isolation',()=>{
 const models=trainDynamic(),before=modelHash(models);
 assert.equal(models.dynamic.grades.length,1092);
 const result=evaluateDynamic(models);
 assert.equal(result.evalRuns,1944);assert.equal(result.trainingDecisionRecords,4368);
 assert.equal(result.modelHash,before);assert.equal(modelHash(models),before);
 assert.equal(result.overall.dynamic.episodes,216);
 for(const row of result.rows){
  assert.equal(row.records.length,5);
  assert.equal(new Set(row.records.slice(1).map(r=>r.selection.id)).size,4);
  if(row.policy!=='dynamic')assert.equal(row.switches,0);
 }
 for(const e of makeDynamicEvaluation().filter((_,i)=>i%12===0)){
  const a=runDynamicEpisode(e,'dynamic',{models}),b=runDynamicEpisode({...e,target:'contested',truth:!e.truth},'dynamic',{models});
  assert.deepEqual(a.records.map(r=>[r.policy,r.selection]),b.records.map(r=>[r.policy,r.selection]));
  assert.equal(a.records[1].policy,runDynamicEpisode(e,'static-learned',{models}).records[1].policy);
 }
});
