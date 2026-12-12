import test from 'node:test';import assert from 'node:assert/strict';import {simplex,regretDesign} from './reciprocal-calibration-regret.mjs';
test('simplex weights normalized',()=>{const rows=simplex(3,4);assert.equal(rows.length,15);assert.ok(rows.every(a=>Math.abs(a.reduce((s,v)=>s+v,0)-1)<1e-12));});
test('mixture hedges opposing losses',()=>{const p=regretDesign([{values:[1,0,1]},{values:[0,1,0]}]);assert.equal(p.pure.worstRegret,1);assert.equal(p.mixed.worstRegret,.5);assert.deepEqual(p.mixed.weights,[.5,.5]);});
