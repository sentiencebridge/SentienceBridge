import {test} from 'node:test';import assert from 'node:assert/strict';import {outcomePlan} from './scenario-outcome-v119.test.mjs';
// Trusted delayed feedback only; preserve normalized prior for missing observations.
export function updateWeights(prior,likelihood,verified){if(!Array.isArray(prior)||!Array.isArray(likelihood)||prior.length!==likelihood.length||!prior.length||prior.length>8||[...prior,...likelihood].some(x=>!Number.isFinite(x)||x<0||x>1)||Math.abs(prior.reduce((a,b)=>a+b,0)-1)>1e-8)throw Error('bounds');if(verified!==true)return prior.slice();const w=prior.map((v,i)=>v*likelihood[i]),s=w.reduce((a,b)=>a+b,0);return s?w.map(v=>v/s):prior.slice()}
test('unverified evidence leaves prior unchanged',()=>assert.deepEqual(updateWeights([.5,.5],[1,0],false),[.5,.5]));
test('verified update changes expected plan',()=>{const w=updateWeights([.5,.5],[.9,.1],true);assert.equal(outcomePlan([{id:'a',cost:1},{id:'b',cost:1}],[[9,5],[0,5]],1,w).expected,'a')});
test('impossible event does not fabricate certainty',()=>assert.deepEqual(updateWeights([.5,.5],[0,0],true),[.5,.5]));
