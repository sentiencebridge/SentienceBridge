import {test} from 'node:test';import assert from 'node:assert/strict';import {timelyQuorum} from './audit-policy-window-v125.test.mjs';
// Trusted host clock high-water mark prevents expired policy revival within this process.
export function monotonicQuorum(check=timelyQuorum){let last=-Infinity;return Object.freeze({verify(records,policy,rev,expected,now){if(!Number.isFinite(now)||now<last)return false;last=now;return check(records,policy,rev,expected,now)}})}
test('rollback rejected after forward observation',()=>{const q=monotonicQuorum(()=>true);assert(q.verify([],{},1,{},10));assert(!q.verify([],{},1,{},9))});
test('nonfinite time rejected',()=>assert(!monotonicQuorum(()=>true).verify([],{},1,{},NaN)));
test('default policy verification still rejects expired policy',()=>assert(!monotonicQuorum().verify([],{issued:0,expires:10},1,{},10)));
