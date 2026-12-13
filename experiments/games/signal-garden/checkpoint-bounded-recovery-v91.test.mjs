import {test} from 'node:test';import assert from 'node:assert/strict';import {recoverBounded} from './checkpoint-clock-v90.test.mjs';
export function boundedRecoveryLedger(){const consumed=new Set();return Object.freeze({recover(snapshot,id,maximum){if(consumed.has(id)||consumed.size>=256)return null;try{const r=recoverBounded(snapshot,id,maximum);if(!r)return null;consumed.add(id);return r}catch{return null}}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('recovery once within bound',()=>{const l=boundedRecoveryLedger();assert(l.recover(s,'a',100));assert.equal(l.recover(s,'a',100),null)});
test('rejected time does not consume ID',()=>{const l=boundedRecoveryLedger();assert.equal(l.recover(s,'a',99),null);assert(l.recover(s,'a',100))});
test('malformed checkpoint fails closed',()=>assert.equal(boundedRecoveryLedger().recover({...s,version:2},'a',100),null));
