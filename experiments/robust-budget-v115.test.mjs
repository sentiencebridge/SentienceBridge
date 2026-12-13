import {test} from 'node:test';import assert from 'node:assert/strict';import {robustPlan} from './robust-planning-v114.mjs';
// Budget uncertainty is a scenario, not permission to execute.
export function budgetRobust(prior,scenarios,budgets){if(!Array.isArray(budgets)||!budgets.length||budgets.length>8||budgets.some(b=>!Number.isFinite(b)||b<=0))throw Error('budgets');const ids=budgets.map(b=>robustPlan(prior,scenarios,b).recommendation);return {recommendation:ids[0]&&ids.every(x=>x===ids[0])?ids[0]:null,authority:false};}
const s={observations:[],experiments:[{id:'x',cost:1,likelihood:[1,0]}]};
test('agreement across feasible budgets',()=>assert.deepEqual(budgetRobust([.5,.5],[s,s],[1,2]),{recommendation:'x',authority:false}));
test('invalid budget rejected',()=>assert.throws(()=>budgetRobust([.5,.5],[s,s],[NaN])));
test('scenario disagreement abstains',()=>assert.equal(budgetRobust([.5,.5],[s,{...s,experiments:[{...s.experiments[0],id:'y'}]}],[1,2]).recommendation,null));
