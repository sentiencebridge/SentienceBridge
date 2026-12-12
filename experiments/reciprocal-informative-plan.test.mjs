import test from 'node:test';
import assert from 'node:assert/strict';
import {observe,informativePlan} from './reciprocal-informative-plan.mjs';
import {solveFinite} from './reciprocal-finite-lookahead.mjs';
const ws=[0,1].flatMap(a=>[0,1].map(b=>({assumptions:{a,b},assessment:String(a^b),p:.25})));
const menu=[{id:'a',cost:.1,availability:.8},{id:'b',cost:.1,availability:.7}];
test('constant availability agrees with independent finite planner',()=>{
 const p=informativePlan(ws,menu,2,id=>id==='a'?.8:.7),q=solveFinite(ws,menu,2);
 assert.equal(p.id,q.id);assert.ok(Math.abs(p.value-q.value)<1e-10);
});
test('failure updates probabilities without deleting admissible worlds',()=>{
 const r=observe(ws,'a',{kind:'failure'},(_,w)=>w.assumptions.a?.9:.2);
 assert.equal(r.worlds.length,4);
 assert.equal(new Set(r.worlds.map(w=>w.assessment)).size,2);
 const p=r.worlds.filter(w=>w.assumptions.a===1).reduce((s,w)=>s+w.p,0);
 assert.ok(Math.abs(p-1/9)<1e-10);
 assert.equal(informativePlan(r.worlds,[],0,()=>.5).value,0);
});
test('success filters identities but not other unresolved identities',()=>{
 const r=observe(ws,'a',{kind:'success',origin:1},()=>.5);
 assert.equal(r.worlds.length,2);assert.ok(r.worlds.every(w=>w.assumptions.a===1));assert.equal(new Set(r.worlds.map(w=>w.assessment)).size,2);
});
test('reject extreme likelihoods and impossible observation',()=>{
 for(const p of [0,1,NaN])assert.throws(()=>observe(ws,'a',{kind:'failure'},()=>p));
 assert.throws(()=>observe(ws,'a',{kind:'success',origin:8},()=>.5));
});
test('informative failure can change which follow-up is worthwhile',()=>{
 const worlds=[{assumptions:{a:0,b:0},assessment:'x',p:.45},{assumptions:{a:1,b:0},assessment:'x',p:.05},{assumptions:{a:0,b:1},assessment:'y',p:.05},{assumptions:{a:1,b:1},assessment:'y',p:.45}];
 // Here b alone resolves the assessment, but response likelihood changes
 // with a. A failed a inquiry therefore changes expected return for b.
 const l=(id,w)=>id==='a'?(w.assumptions.a?.9:.1):(w.assumptions.a?.9:.1);
 const before=informativePlan(worlds,[{id:'b',cost:.3}],1,l);
 const post=observe(worlds,'a',{kind:'failure'},l).worlds;
 const after=informativePlan(post,[{id:'b',cost:.3}],1,l);
 assert.equal(before.id,'b');assert.equal(after.id,null);
});
