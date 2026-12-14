import {test} from 'node:test';import assert from 'node:assert/strict';import {progressMilestones} from './progression-v100.test.mjs';
export function challengeMenu(input,completed){const base=progressMilestones(input,completed);const alternatives=[0,1,2].map(i=>progressMilestones({...input,seed:(input.seed+i*7919)>>>0},completed).challenge);return {recommended:base.challenge,alternatives,milestones:base.milestones,uniqueCompleted:base.uniqueCompleted,telemetry:false,automaticSelection:false}}
const input={seed:42,tier:'medium',feedback:['too_easy','too_easy'],adaptive:false};
test('three bounded alternatives preserve manual tier',()=>{const m=challengeMenu(input,['a']);assert.equal(m.alternatives.length,3);assert(m.alternatives.every(x=>x.tier==='medium'));assert.equal(m.automaticSelection,false)});
test('deterministic menu',()=>assert.deepEqual(challengeMenu(input,['a']),challengeMenu(input,['a'])));
test('no inflated achievements',()=>assert.equal(challengeMenu(input,['a','a']).uniqueCompleted,1));
