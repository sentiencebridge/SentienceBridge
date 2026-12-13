import test from 'node:test';
import assert from 'node:assert/strict';
import {POLICIES,emptyStrategyModel,observeStrategy,freezeStrategy,chooseStrategy} from './cognitive-strategy-self-model.mjs';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {makeHybridStressEpisodes} from './hybrid-planner-fixtures.mjs';
import {makeStrategyEvaluation} from './strategy-selection-evaluation.mjs';
import {initialContext,trainStrategies,evaluateStrategies,modelHash} from './strategy-selection-benchmark.mjs';
const grade=(id,context,policy,correct)=>({id:'train_'+id,context,policy,correct,falseCommitment:false,unsupportedCommitment:false,firstCorrect:correct?2:null,budget:4,grader:'synthetic:external_fixture_grader'});
test('different externally graded contexts can lead to different learned strategies',()=>{
 let m=emptyStrategyModel();
 for(let i=0;i<8;i++){
  m=observeStrategy(m,grade('a'+i,'gap|reports','active',true));
  m=observeStrategy(m,grade('b'+i,'gap|reports','hybrid-two',false));
  m=observeStrategy(m,grade('c'+i,'settled|lifecycle','active',false));
  m=observeStrategy(m,grade('d'+i,'settled|lifecycle','hybrid-two',true));
 }
 m=freezeStrategy(m);
 assert.equal(chooseStrategy(m,'gap|reports').policy,'active');
 assert.equal(chooseStrategy(m,'settled|lifecycle').policy,'hybrid-two');
 assert.equal(chooseStrategy(m,'gap|reports',{globalOnly:true}).policy,chooseStrategy(m,'settled|lifecycle',{globalOnly:true}).policy);
 assert.throws(()=>observeStrategy(m,grade('extra','gap|reports','active',true)),/trainable/);
});
test('reject duplicate and current-answer fields in external grades',()=>{
 const g=grade('a','gap|reports','active',true),m=observeStrategy(emptyStrategyModel(),g);
 assert.throws(()=>observeStrategy(m,g),/Duplicate/);
 assert.throws(()=>observeStrategy(m,{...g,id:'train_b',truth:true}),/Invalid/);
});
test('evaluation has disjoint subjects, claim ids, episode ids and structural family labels',()=>{
 const train=[...makeAcquisitionEpisodes(),...makeHybridStressEpisodes()],ev=makeStrategyEvaluation();
 assert.equal(train.length,156);assert.equal(ev.length,96);
 for(const e of ev){
  assert.ok(!train.some(t=>t.id===e.id||t.claim.id===e.claim.id||t.claim.subject===e.claim.subject||t.family===e.family));
  assert.equal(e.options.length,8);
  assert.equal(initialContext(e),initialContext({...e,target:'contested',truth:!e.truth,family:'hidden'}));
 }
});
test('frozen evaluation paired budgets and model hash; training feedback is not updated',()=>{
 const model=trainStrategies(),before=modelHash(model);
 assert.equal(model.observations.length,1092);
 const result=evaluateStrategies(model);
 assert.equal(result.evalRuns,2592);
 assert.equal(result.modelHash,before);assert.equal(modelHash(model),before);
 assert.equal(result.overall['context-learned'].episodes,288);
 for(const row of result.rows){
  assert.equal(row.records.length,5);
  assert.equal(new Set(row.records.slice(1).map(x=>x.selection.id)).size,4);
  assert.ok(POLICIES.includes(row.selected));
 }
 const subset=makeStrategyEvaluation().slice(0,2);
 const a=evaluateStrategies(model,subset),b=evaluateStrategies(model,subset.map(e=>({...e,target:'contested',truth:!e.truth})));
 assert.deepEqual(a.rows.map(r=>[r.selected,r.records.map(x=>x.selection)]),b.rows.map(r=>[r.selected,r.records.map(x=>x.selection)]));
});
