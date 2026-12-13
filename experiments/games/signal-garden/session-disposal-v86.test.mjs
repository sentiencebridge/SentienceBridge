import {test} from 'node:test';import assert from 'node:assert/strict';import {uniqueSession} from './session-epoch-v85.test.mjs';
export function disposableSession(now,onComplete){const s=uniqueSession(now,onComplete);let closed=false;return Object.freeze({start:(...a)=>!closed&&s.start(...a),finish:id=>!closed&&s.finish(id),pause:v=>{if(!closed)s.pause(v)},remaining:()=>closed?null:s.remaining(),dispose(){closed=true}})}
test('disposed session cannot complete or restart',()=>{let n=0;const s=disposableSession(()=>0,()=>n++);s.start('a',10);s.dispose();assert(!s.finish('a'));assert(!s.start('b',10));assert.equal(n,0)});
test('disposed timer not exposed',()=>{const s=disposableSession(()=>0,()=>{});s.start('a',10);s.dispose();assert.equal(s.remaining(),null)});
test('normal completion still works',()=>{const s=disposableSession(()=>0,()=>{});assert(s.start('a',10));assert(s.finish('a'))});
