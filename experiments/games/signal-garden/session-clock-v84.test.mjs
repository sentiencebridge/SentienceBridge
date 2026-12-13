import {test} from 'node:test';import assert from 'node:assert/strict';import {timedChallenge} from './clock-session-v83.test.mjs';
// One clock per challenge; explicit pause, no automatic completion.
export function challengeSession(now,onComplete){let c=null,id=null;return Object.freeze({start(next,seconds){if(typeof next!=='string'||!next||next===id)return false;c=timedChallenge({seconds,now,onComplete:()=>onComplete(next)});id=next;return true},pause(v){c?.pause(v)},finish(next){return next===id&&!!c?.finish()},remaining:()=>c?.remaining()??null})}
test('stale challenge event ignored',()=>{let a=[];const s=challengeSession(()=>0,x=>a.push(x));s.start('one',10);s.start('two',10);assert(!s.finish('one'));assert(s.finish('two'));assert.deepEqual(a,['two'])});
test('same ID cannot reset timer',()=>{let t=0;const s=challengeSession(()=>t,()=>{});s.start('one',10);t=2000;assert(!s.start('one',10));assert.equal(s.remaining(),8000)});
test('pause blocks completion',()=>{const s=challengeSession(()=>0,()=>{});s.start('a',null);s.pause(true);assert(!s.finish('a'))});
