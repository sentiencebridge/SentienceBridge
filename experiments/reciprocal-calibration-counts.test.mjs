import test from 'node:test';import assert from 'node:assert/strict';
import {countWeights} from './reciprocal-calibration-counts.mjs';
test('known distribution',()=>assert.deepEqual(countWeights(2,.5),[.25,.5,.25]));
test('normalization and expectation',()=>{for(const p of [.55,.75,.95])for(const n of [4,8,32]){const w=countWeights(n,p);assert.ok(Math.abs(w.reduce((a,b)=>a+b,0)-1)<1e-10);assert.ok(Math.abs(w.reduce((a,b,k)=>a+b*k,0)-n*p)<1e-10);}});
test('invalid parameters',()=>{assert.throws(()=>countWeights(-1,.5));assert.throws(()=>countWeights(8,1.1));});
