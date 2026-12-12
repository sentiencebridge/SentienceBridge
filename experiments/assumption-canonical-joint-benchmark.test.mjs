import test from 'node:test';
import assert from 'node:assert/strict';
import {buildCanonical} from './cognitive-assumption-canonical.mjs';
import {weightedCanonical} from './cognitive-assumption-canonical-plan.mjs';
import {jointWorlds,fitJoint,planJoint} from './cognitive-assumption-joint.mjs';
import {evaluateJoint} from './assumption-canonical-joint-benchmark.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeCanonicalCases} from './assumption-canonical-benchmark.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
test('learned pair potential keeps all worlds possible and normalized',()=>{
 const m=trainRobust(),joint=fitJoint([...makeAssumptionEvaluation(),...makeResolutionEvaluation()],m,buildCanonical);
 assert.equal(joint.observations,144);
 const ep=makeCanonicalCases()[0],t=buildCanonical(ep.input,{limit:1024});
 const before=structuredClone(joint),w=jointWorlds(ep.input,t,m,joint);
 assert.equal(w.length,t.worlds.length);assert.ok(w.every(x=>x.p>0));
 assert.ok(Math.abs(w.reduce((s,x)=>s+x.p,0)-1)<1e-9);
 const zero=structuredClone(joint);for(const x of Object.values(zero.coefficients))x.theta=0;
 const a=weightedCanonical(ep.input,t,m),b=jointWorlds(ep.input,t,m,zero);
 assert.ok(a.every((x,i)=>Math.abs(x.p-b[i].p)<1e-12));
 assert.deepEqual(joint,before);
});
test('joint conditional planning preserves conclusions and budgets',()=>{
 const r=evaluateJoint(trainRobust(),makeCanonicalCases().filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,36);
 for(const row of r.rows){
  assert.ok(row.trace.length<=3);assert.equal(row.unsupported,false);
  assert.ok(row.utility<=row.oracle+1e-9);
  assert.ok(row.pairBrier>=0&&row.pairBrier<=1);
  assert.ok(Number.isFinite(row.patternLogLoss));
 }
});
