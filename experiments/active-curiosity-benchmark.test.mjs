import test from 'node:test';
import assert from 'node:assert/strict';
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
import {runEpisode,runAcquisitionBenchmark,selectLead} from './active-curiosity-benchmark.mjs';
const episodes=makeAcquisitionEpisodes();
test('balanced eight-family acquisition fixtures and public lead separation',()=>{
 assert.equal(episodes.length,96);
 for(const ep of episodes){
  assert.equal(ep.options.length,8);
  assert.equal(new Set(ep.options.map(o=>o.descriptor.id)).size,8);
  for(const o of ep.options)assert.ok(Object.keys(o.descriptor).every(k=>['id','kind','origin','topic','memoryId'].includes(k)));
 }
});
test('matched budgets and no repeated purchase',()=>{
 for(const ep of episodes)for(const policy of ['passive','fixed-priority','active']){
  const r=runEpisode(ep,policy);
  assert.equal(r.records.length,5);
  assert.equal(new Set(r.records.slice(1).map(x=>x.selection.id)).size,4);
 }
});
test('state-dependent ranking prioritizes current correction over unrelated lead',()=>{
 const choices=[{id:'a',kind:'report',topic:'other'},{id:'b',kind:'revision',topic:'target',memoryId:'mem_a'},{id:'c',kind:'report',topic:'target',origin:'synthetic:new'}];
 const state={memory:[{id:'mem_a',source:'synthetic:a'}]};
 const report={claim:{activeMemoryIds:['mem_a'],sourceEstimates:[],assessment:'contested'}};
 assert.equal(selectLead('active',choices,state,report),'b');
 report.claim.activeMemoryIds=[];
 assert.equal(selectLead('active',choices,state,report),'c');
});
test('hidden target never changes selection or inference',()=>{
 const ep=episodes[0],a=runEpisode(ep,'active');
 const b=runEpisode({...ep,target:'contested',truth:!ep.truth},'active');
 assert.deepEqual(a.records.map(r=>[r.selection,r.assessment]),b.records.map(r=>[r.selection,r.assessment]));
});
test('deterministic evaluation and immutable fixtures',()=>{
 const ep=episodes[25],before=JSON.stringify(ep);
 assert.deepEqual(runEpisode(ep,'active',{seed:109}),runEpisode(ep,'active',{seed:109}));
 assert.equal(JSON.stringify(ep),before);
});
test('no decisive evidence from inconclusive leads; unresolved conflict stays contested',()=>{
 for(const ep of episodes.filter(x=>['irrelevant-leads','unresolved-conflict'].includes(x.family))){
  const r=runEpisode(ep,'active');
  assert.equal(r.finalCorrect,true);
 }
});
test('full paired benchmark preserves all runs and matched request counts',()=>{
 const r=runAcquisitionBenchmark();
 assert.equal(r.runs,864);
 for(const m of Object.values(r.overall))assert.equal(m.episodes,288);
 assert.ok(r.rows.every(x=>x.records.length===5));
});
