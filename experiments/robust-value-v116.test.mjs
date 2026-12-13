import {test} from 'node:test';import assert from 'node:assert/strict';import {budgetRobust} from './robust-budget-v115.test.mjs';
// Require a recommendation to survive independent leave-one-scenario-out perturbations.
export function stableRecommendation(prior,scenarios,budgets){if(!Array.isArray(scenarios)||scenarios.length<3||scenarios.length>8)throw Error('scenario count');const full=budgetRobust(prior,scenarios,budgets).recommendation;const checks=scenarios.map((_,i)=>budgetRobust(prior,scenarios.filter((_,j)=>j!==i),budgets).recommendation);return {recommendation:full&&checks.every(x=>x===full)?full:null,checks,authority:false};}
const s={observations:[],experiments:[{id:'x',cost:1,likelihood:[1,0]}]};
test('stable recommendation under scenario removal',()=>assert.deepEqual(stableRecommendation([.5,.5],[s,s,s],[1,2]),{recommendation:'x',checks:['x','x','x'],authority:false}));
test('discordance abstains',()=>assert.equal(stableRecommendation([.5,.5],[s,s,{...s,experiments:[{...s.experiments[0],id:'y'}]}],[1,2]).recommendation,null));
test('insufficient scenario count rejects',()=>assert.throws(()=>stableRecommendation([.5,.5],[s,s],[1])));
