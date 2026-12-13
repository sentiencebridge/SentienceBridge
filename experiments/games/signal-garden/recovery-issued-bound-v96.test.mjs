import {test} from 'node:test';import assert from 'node:assert/strict';import {issuedRecovery} from './recovery-issued-v95.test.mjs';
// The trusted host supplies maximum time when issuing the snapshot, not at recovery.
export function boundedIssue(scope,epoch,generation){const l=issuedRecovery(scope,epoch,generation),limits=new Map();return Object.freeze({issue(s,limit){if(!Number.isSafeInteger(limit)||limit<0||!s||!Number.isSafeInteger(s.remainingMs)||s.remainingMs<0||s.remainingMs>limit||limits.size>=256||!l.issue(s))return false;limits.set(s.id,limit);return true},recover(id){if(!limits.has(id))return null;const r=l.recover(id,limits.get(id));if(r)limits.delete(id);return r}})}
const s={version:1,id:'a',remainingMs:100,completed:false,paused:true};
test('excess time rejected before issuance',()=>assert(!boundedIssue('p','e',1).issue(s,99)));
test('host-issued bound retained on recovery',()=>{const l=boundedIssue('p','e',1);assert(l.issue(s,100));assert.equal(l.recover('a').remainingMs,100);assert.equal(l.recover('a'),null)});
test('unknown snapshot cannot recover',()=>assert.equal(boundedIssue('p','e',1).recover('a'),null));
