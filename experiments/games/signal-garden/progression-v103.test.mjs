import {test} from 'node:test';import assert from 'node:assert/strict';import {selectChallenge} from './progression-v102.test.mjs';
export function nextRound(input,completed,index,feedback){if(!['too_easy','too_hard','just_right'].includes(feedback))throw Error('feedback');return selectChallenge({...input,feedback:[...(input.feedback||[]),feedback].slice(-5)},completed,index)}
const input={seed:42,tier:'medium',feedback:[],adaptive:false};
test('manual mode preserved across feedback',()=>assert.equal(nextRound(input,[],1,'too_easy').selected.tier,'medium'));
test('invalid feedback rejected',()=>assert.throws(()=>nextRound(input,[],0,'invalid')));
test('no automatic achievement or tracking',()=>{const r=nextRound(input,['a','a'],2,'just_right');assert.deepEqual(r.milestones,[1]);assert.equal(r.telemetry,false)});
