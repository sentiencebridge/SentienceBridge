import test from 'node:test';
import assert from 'node:assert/strict';
import {solveFinite} from './reciprocal-finite-lookahead.mjs';
const worlds=[0,1].flatMap(a=>[0,1].map(b=>({assumptions:{a,b},assessment:String(a^b),p:.25})));
const menu=[{id:'a',cost:.15,availability:1},{id:'b',cost:.15,availability:1}];
test('two-query synergy has positive value while one-step stops',()=>{assert.equal(solveFinite(worlds,menu,1).id,null);const p=solveFinite(worlds,menu,2);assert.equal(p.id,'a');assert.ok(Math.abs(p.value-.7)<1e-12);});
test('prohibitive cost and zero availability stop',()=>{assert.equal(solveFinite(worlds,menu.map(a=>({...a,cost:.6})),2).id,null);assert.equal(solveFinite(worlds,menu.map(a=>({...a,availability:0})),2).id,null);});
test('invariant conclusion never buys evidence',()=>{assert.deepEqual(solveFinite(worlds.map(w=>({...w,assessment:'same'})),menu,2),{id:null,value:1,actions:[]});});
