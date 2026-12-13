import {test} from 'node:test';import assert from 'node:assert/strict';import {reviewWithinSession} from './recount-batch-freshness-v123.test.mjs';
export function reviewSessionLedger(check=reviewWithinSession){const used=new Set();return Object.freeze({review(entries,keys,expected,session,now){if(!session||typeof session.id!=='string'||!session.id||session.id.length>128||used.has(session.id)||used.size>=256||!check(entries,keys,expected,session,now))return false;used.add(session.id);return true}})}
test('accepted review consumed once',()=>{const l=reviewSessionLedger(()=>true),s={id:'a'};assert(l.review([],null,[],s,0));assert(!l.review([],null,[],s,0))});
test('failed review does not consume ID',()=>{let valid=false;const l=reviewSessionLedger(()=>valid),s={id:'a'};assert(!l.review([],null,[],s,0));valid=true;assert(l.review([],null,[],s,0))});
test('default rejects invalid session',()=>assert(!reviewSessionLedger().review([],new Map(),[],{id:'a'},0)));
