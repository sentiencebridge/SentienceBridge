import {test} from 'node:test';import assert from 'node:assert/strict';import {guardedProgress} from './progression-v116.test.mjs';import {solve} from './solver-v2.mjs';
// Host receives a detached view; mutation cannot alter internal puzzle state.
export function detachedProgress(input,render,clock){return guardedProgress(input,v=>render(structuredClone(v)),clock)}
test('host mutation of rendered stats cannot change verified state',()=>{let t=0,v;const c=detachedProgress({seed:42,tier:'medium',feedback:[],adaptive:false},x=>{v=x;if(x.stats)x.stats.lifetimeCompleted=99},()=>t);c.choose(0,'just_right');t=100;for(const a of solve(v.game))c.play(a);assert.equal(c.stats().lifetimeCompleted,1)});
