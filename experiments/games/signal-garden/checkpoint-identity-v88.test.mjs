import {test} from 'node:test';import assert from 'node:assert/strict';import {recoverChallenge} from './session-recovery-v87.test.mjs';
export function recoverExpected(snapshot,id){if(typeof id!=='string'||snapshot?.id!==id)return null;return recoverChallenge(snapshot)}
test('matching paused state restored',()=>assert.equal(recoverExpected({version:1,id:'a',remainingMs:10,completed:false,paused:true},'a').remainingMs,10));
test('stale challenge ignored',()=>assert.equal(recoverExpected({version:1,id:'a',remainingMs:10,completed:false,paused:true},'b'),null));
test('missing checkpoint ignored',()=>assert.equal(recoverExpected(null,'a'),null));
