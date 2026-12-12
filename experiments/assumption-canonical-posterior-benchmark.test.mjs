import test from 'node:test';
import assert from 'node:assert/strict';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {evaluatePosterior,executePosterior} from './assumption-canonical-posterior-benchmark.mjs';
test('contingent execution uses observed identity equivalence, including shared novel identities',()=>{
 const models=trainRobust(),ep=makeCanonicalCases()[24],t=buildCanonical(ep.input,{limit:1024});
 const before=structuredClone(ep.input),[a,b,c]=t.ids;
 const menu=t.ids.map(id=>({id,cost:0,availability:1}));
 for(const actual of [{[a]:'synthetic:new_x',[b]:'synthetic:new_x',[c]:'synthetic:new_y'},{[a]:'synthetic:new_x',[b]:'synthetic:new_y',[c]:'synthetic:new_z'}]){
  const r=executePosterior(ep.input,menu,actual,Object.fromEntries(t.ids.map(id=>[id,true])),models,3,{audit:true});
  assert.ok(r.checks>=1);
  assert.ok(r.maxError<1e-9);
  assert.equal(new Set(r.trace.map(x=>x.id)).size,r.trace.length);
 }
 assert.deepEqual(ep.input,before);
});
test('posterior and recomputed policies respect budget, oracle and conclusion invariants',()=>{
 const r=evaluatePosterior(trainRobust(),makeCanonicalCases().filter((_,i)=>i%12===0),{bruteEvery:2});
 assert.equal(r.evalRuns,36);
 assert.ok(r.exactComparisons>=9);
 assert.ok(r.maxError<1e-9);
 for(const row of r.rows){
  assert.ok(row.trace.length<=3);
  assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
 }
});
