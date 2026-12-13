import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {planResearch} from './cognitive-assumption-lookahead.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {evaluatePlanning,makePlanningCases} from './assumption-lookahead-benchmark.mjs';
test('lookahead accounts for compound research and unavailable answers without modifying evidence',()=>{
 const models=trainRobust(),ep=makePlanningCases()[48],t=buildEnvironments(ep.input);
 const before=structuredClone(ep.input),menu=t.ids.map(id=>({id,cost:.15,availability:1}));
 const myopic=planResearch(ep.input,t,models,menu,{mode:'myopic'});
 const look=planResearch(ep.input,t,models,menu,{mode:'lookahead'});
 assert.ok(look.value>myopic.value+1e-9);
 assert.ok(look.id);
 assert.equal(planResearch(ep.input,t,models,menu.map(x=>({...x,availability:0}))).id,null);
 assert.equal(planResearch(ep.input,t,models,menu,{budget:0}).id,null);
 assert.deepEqual(ep.input,before);
});
test('paired planning respects budgets, oracle bounds and conservative reasoning',()=>{
 const models=trainRobust(),r=evaluatePlanning(models,makePlanningCases().filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,54);
 for(const row of r.rows){
  assert.ok(row.trace.length<=2);
  assert.equal(new Set(row.trace.map(t=>t.id)).size,row.trace.length);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
});
