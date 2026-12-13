import {test} from 'node:test';import assert from 'node:assert/strict';import {analyzeOwnerMemoryState} from './live_graph_adapter_v98.mjs';import {verifyLiveReport} from './live_report_v98.mjs';
test('deployed extractor exact agreement, altered relation and changed memory denied',()=>{
 const state={memory:[{text:'Alpha may support beta.',source:'fixture'}]},start='alpha',end='beta',r={status:'experimental',start,end,...analyzeOwnerMemoryState(state,{start,end},{maxMemories:100})};
 assert.equal(r.paths.length,1);assert.equal(verifyLiveReport(r,state,start,end).decision,null);
 for(const f of [x=>x.paths[0].relation[0].modality='asserted',x=>x.paths[0].relation[0].predicate='contradicts',x=>x.paths[0].evidence[0].quote='Alpha may support beta',x=>x.graph.edgeCount++]){
  const bad=structuredClone(r);f(bad);assert.equal(verifyLiveReport(bad,state,start,end),null);
 }
 assert.equal(verifyLiveReport(r,{memory:[]},start,end),null);
});