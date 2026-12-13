import {test} from 'node:test';import assert from 'node:assert/strict';
// Compare explicitly supplied bounded scenario utilities; never execute plans.
export function minimaxRegret(actions,scenarios){if(!Array.isArray(actions)||!actions.length||actions.length>32||new Set(actions).size!==actions.length||actions.some(x=>typeof x!=='string')||!Array.isArray(scenarios)||scenarios.length<2||scenarios.length>8||scenarios.some(x=>!Array.isArray(x)||x.length!==actions.length||x.some(v=>!Number.isFinite(v)||Math.abs(v)>1e6)))throw Error('bounds');const regrets=actions.map((action,i)=>({action,worst:Math.max(...scenarios.map(s=>Math.max(...s)-s[i]))}));const best=Math.min(...regrets.map(r=>r.worst));const tied=regrets.filter(r=>r.worst===best);return {recommendation:tied.length===1?tied[0].action:null,regrets,authority:false}}
test('minimax favors robust action',()=>assert.equal(minimaxRegret(['a','b','c'],[[9,6,0],[0,6,9]]).recommendation,'b'));
test('ties abstain',()=>assert.equal(minimaxRegret(['a','b'],[[1,0],[0,1]]).recommendation,null));
test('malformed utility fails closed',()=>assert.throws(()=>minimaxRegret(['a','b'],[[1,0],[NaN,1]])));
