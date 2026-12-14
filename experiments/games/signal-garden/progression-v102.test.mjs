import {test} from 'node:test';import assert from 'node:assert/strict';import {challengeMenu} from './progression-v101.test.mjs';
export function selectChallenge(input,completed,index){if(!Number.isInteger(index)||index<0||index>2)throw Error('choice');const menu=challengeMenu(input,completed);return {selected:menu.alternatives[index],index,milestones:menu.milestones,telemetry:false}}
const input={seed:42,tier:'medium',feedback:[],adaptive:false};
test('explicit choice required',()=>assert.throws(()=>selectChallenge(input,[],undefined)));
test('selection retains manual difficulty',()=>assert.equal(selectChallenge(input,[],2).selected.tier,'medium'));
test('choice does not fabricate achievement',()=>assert.deepEqual(selectChallenge(input,['a','a'],1).milestones,[1]));
