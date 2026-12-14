import {test} from 'node:test';import assert from 'node:assert/strict';import {nextProgress} from './progression-v76.mjs';
export function progressMilestones(input,completed){if(!Array.isArray(completed)||completed.length>128||completed.some(x=>typeof x!=='string'||!x||x.length>128))throw Error('completed');const count=new Set(completed).size;return {...nextProgress(input),milestones:[1,5,10,25,50].filter(n=>n<=count),uniqueCompleted:count,telemetry:false}}
const input={seed:42,tier:'medium',feedback:['too_easy','too_easy'],adaptive:false};
test('manual difficulty stays selected',()=>assert.equal(progressMilestones(input,[]).challenge.tier,'medium'));
test('repeat completion cannot inflate milestones',()=>{const a=progressMilestones(input,['a','a','a','a','a']);assert.equal(a.uniqueCompleted,1);assert.deepEqual(a.milestones,[1]);assert.equal(a.telemetry,false)});
test('unique completions unlock milestones',()=>assert.deepEqual(progressMilestones(input,['a','b','c','d','e']).milestones,[1,5]));
