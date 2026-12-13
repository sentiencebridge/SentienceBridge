import {test} from 'node:test';import assert from 'node:assert/strict';import {pauseClock} from './pause-clock-v82.test.mjs';
export function timedChallenge({seconds,now,onComplete}){if(typeof onComplete!=='function')throw Error('complete');const clock=pauseClock(seconds,now);let paused=false,done=false;return Object.freeze({pause(v){clock.pause(v);paused=v},remaining:()=>clock.remaining(),finish(){if(done||paused||clock.expired())return false;done=true;onComplete();return true}})}
test('completion once only',()=>{let t=0,n=0;const c=timedChallenge({seconds:10,now:()=>t,onComplete:()=>n++});assert(c.finish());assert(!c.finish());assert.equal(n,1)});
test('paused completion blocked',()=>{const c=timedChallenge({seconds:null,now:()=>0,onComplete(){}});c.pause(true);assert(!c.finish());c.pause(false);assert(c.finish())});
test('expired challenge cannot complete',()=>{let t=0;const c=timedChallenge({seconds:1,now:()=>t,onComplete(){}});t=1000;assert(!c.finish())});
