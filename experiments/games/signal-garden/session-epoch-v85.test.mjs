import {test} from 'node:test';import assert from 'node:assert/strict';import {challengeSession} from './session-clock-v84.test.mjs';
// Prevent re-use of completed challenge identifiers within a bounded session.
export function uniqueSession(now,onComplete){const s=challengeSession(now,onComplete),seen=new Set();return Object.freeze({start(id,seconds){if(seen.has(id)||seen.size>=256)return false;if(!s.start(id,seconds))return false;seen.add(id);return true},finish:id=>s.finish(id),pause:v=>s.pause(v),remaining:()=>s.remaining()})}
test('old challenge cannot restart',()=>{const s=uniqueSession(()=>0,()=>{});assert(s.start('a',10));assert(s.finish('a'));assert(s.start('b',10));assert(!s.start('a',10))});
test('late completion rejected',()=>{const s=uniqueSession(()=>0,()=>{});s.start('a',null);s.start('b',null);assert(!s.finish('a'));assert(s.finish('b'))});
test('invalid start does not consume ID',()=>{const s=uniqueSession(()=>0,()=>{});assert.throws(()=>s.start('a',-1));assert(s.start('a',10))});
