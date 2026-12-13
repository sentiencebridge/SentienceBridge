import {test} from 'node:test';import assert from 'node:assert/strict';import {matchesReviewDigest} from './recount-digest-check-v126.test.mjs';import {sessionDigest} from './recount-session-binding-v125.test.mjs';
export function digestLedger(){const used=new Set();return Object.freeze({consume(id,entries,digest){if(used.has(id)||used.size>=256||!matchesReviewDigest(id,entries,digest))return false;used.add(id);return true}})}
const e=[{scope:'A',sha256:'a'.repeat(64)}],d=sessionDigest('s',e);
test('valid digest consumed once',()=>{const l=digestLedger();assert(l.consume('s',e,d));assert(!l.consume('s',e,d))});
test('bad digest not consumed',()=>{const l=digestLedger();assert(!l.consume('s',e,'b'.repeat(64)));assert(l.consume('s',e,d))});
test('different session digest rejected',()=>assert(!digestLedger().consume('t',e,d)));
