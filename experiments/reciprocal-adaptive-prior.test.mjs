import test from 'node:test';import assert from 'node:assert/strict';import {adaptiveDesign} from './reciprocal-adaptive-prior.mjs';
const rs=[{accuracy:.55,prior:.8,baseline:12,fixed:9,counts:{4:Array(5).fill(9),8:Array(9).fill(9)}},{accuracy:.95,prior:.2,baseline:9,fixed:12,counts:{4:Array(5).fill(12),8:Array(9).fill(12)}}];
test('weighted prior influences stopping choice',()=>{const p=adaptiveDesign(rs,10);assert.equal(p.start.action,'no_check');assert.ok(Math.abs(p.meanUtility-11.4)<1e-9);assert.ok(Math.abs(p.start.value-p.meanUtility)<1e-9);});
test('invalid prior rejected',()=>assert.throws(()=>adaptiveDesign(rs.map(r=>({...r,prior:.2})),1)));
