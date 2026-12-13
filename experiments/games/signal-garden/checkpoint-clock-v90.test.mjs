import {test} from 'node:test';import assert from 'node:assert/strict';import {recoverExpected} from './checkpoint-identity-v88.test.mjs';
// Paused recovery must not grant extra time relative to trusted prior remaining budget.
export function recoverBounded(snapshot,id,maximum){if(!Number.isFinite(maximum)||maximum<0)return null;const s=recoverExpected(snapshot,id);if(!s||s.remainingMs===null||s.remainingMs>maximum)return null;return s}
test('time extension rejected',()=>assert.equal(recoverBounded({version:1,id:'a',remainingMs:200,completed:false,paused:true},'a',100),null));
test('equal budget accepted',()=>assert.equal(recoverBounded({version:1,id:'a',remainingMs:100,completed:false,paused:true},'a',100).remainingMs,100));
test('invalid maximum rejected',()=>assert.equal(recoverBounded(null,'a',NaN),null));
