import test from 'node:test';
import assert from 'node:assert/strict';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical,planCanonical} from './cognitive-assumption-canonical-plan.mjs';
import {evaluateCanonicalPlan,referencePlan} from './assumption-canonical-plan-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
test('compressed mass preserves concrete assignment probabilities and query values',()=>{
 const m=trainRobust(),ep=makeCanonicalCases()[12],t=buildCanonical(ep.input,{limit:1024});
 const w=weightedCanonical(ep.input,t,m);
 assert.ok(Math.abs(w.reduce((s,x)=>s+x.p,0)-1)<1e-9);
 assert.equal(w.reduce((s,x)=>s+x.multiplicity,0),t.cartesianCount);
 assert.ok(w.every(x=>x.p>0));
 const menu=t.ids.map(id=>({id,cost:.12,availability:.8}));
 for(const budget of [1,2,3]){
  const a=planCanonical(ep.input,t,m,menu,{budget}),b=referencePlan(ep.input,t,m,menu,budget);
  assert.ok(Math.abs(a.value-b.value)<1e-9);
 }
 assert.equal(planCanonical(ep.input,t,m,menu,{budget:0}).id,null);
});
test('three-step execution preserves budgets, evidence soundness and oracle bounds',()=>{
 const r=evaluateCanonicalPlan(trainRobust(),makeCanonicalCases().filter((_,i)=>i%12===0),{bruteEvery:3});
 assert.equal(r.evalRuns,36);
 assert.equal(r.exactComparisons,6);
 for(const row of r.rows){
  assert.ok(row.trace.length<=(row.mode==='two-step'?2:3));
  assert.equal(new Set(row.trace.map(x=>x.id)).size,row.trace.length);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
});
