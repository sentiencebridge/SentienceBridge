import {test} from 'node:test';import assert from 'node:assert/strict';import {generationRecovery} from './recovery-generation-v94.test.mjs';
// Only host-issued snapshots are recoverable through this in-memory gate.
export function issuedRecovery(scope,epoch,generation){const r=generationRecovery(scope,epoch,generation),issued=new Map();return Object.freeze({issue(snapshot){if(!snapshot||typeof snapshot.id!=='string'||issued.size>=256||issued.has(snapshot.id))return false;issued.set(snapshot.id,structuredClone(snapshot));return true},recover(id,max){const s=issued.get(id);if(!s)return null;const result=r.recover(s,id,max,scope,epoch,generation);if(result)issued.delete(id);return result}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('unissued checkpoint rejected',()=>assert.equal(issuedRecovery('p','e',2).recover('a',100),null));
test('mutated caller snapshot cannot increase stored time',()=>{const l=issuedRecovery('p','e',2),x={...s};assert(l.issue(x));x.remainingMs=200;assert.equal(l.recover('a',200).remainingMs,100)});
test('issued checkpoint consumed once',()=>{const l=issuedRecovery('p','e',2);l.issue(s);assert(l.recover('a',100));assert.equal(l.recover('a',100),null)});
