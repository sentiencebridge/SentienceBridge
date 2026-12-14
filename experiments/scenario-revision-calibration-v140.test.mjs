import {test} from 'node:test';import assert from 'node:assert/strict';import {evaluateGroups} from './scenario-revision-calibration-v139.test.mjs';
export function evaluateCoverage(calibration,held){const r=evaluateGroups(calibration,held);return {...r,coverage:r.groups.reduce((s,g)=>s+g.accepted,0)/Math.max(1,r.groups.reduce((s,g)=>s+g.n,0)),worstRisk:r.groups.some(g=>g.risk===null)?null:Math.max(...r.groups.map(g=>g.risk)),unassessed:r.groups.filter(g=>g.risk===null).map(g=>g.group)}}
const good=Array.from({length:20},()=>({confidence:.9,correct:true})),c=new Map([['a',good],['b',good]]);
test('worst group error cannot be hidden by pooling',()=>{const r=evaluateCoverage(c,new Map([['a',good],['b',good.map(x=>({...x,correct:false}))]]));assert.equal(r.worstRisk,1);assert.equal(r.coverage,1)});
test('empty held group is unassessed',()=>{const r=evaluateCoverage(c,new Map([['a',good],['b',[]]]));assert.equal(r.worstRisk,null);assert.deepEqual(r.unassessed,['b'])});
test('no accepted decisions is not zero risk',()=>{const bad=good.map(x=>({...x,correct:false}));const r=evaluateCoverage(new Map([['a',bad],['b',good]]),c);assert.equal(r.coverage,0);assert.equal(r.worstRisk,null)});
