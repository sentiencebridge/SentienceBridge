import {test} from 'node:test';import assert from 'node:assert/strict';import {recoverExpected} from './checkpoint-identity-v88.test.mjs';
export function recoveryLedger(){const used=new Set();return Object.freeze({recover(snapshot,id){if(used.has(id)||used.size>=256)return null;const r=recoverExpected(snapshot,id);if(!r)return null;used.add(id);return r}})}
const s={version:1,id:'a',remainingMs:10,completed:false,paused:true};
test('checkpoint restored once',()=>{const r=recoveryLedger();assert(r.recover(s,'a'));assert.equal(r.recover(s,'a'),null)});
test('wrong identity not consumed',()=>{const r=recoveryLedger();assert.equal(r.recover(s,'b'),null);assert(r.recover(s,'a'))});
test('missing checkpoint fails closed',()=>assert.equal(recoveryLedger().recover(null,'a'),null));
