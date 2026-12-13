import {test} from 'node:test';import assert from 'node:assert/strict';import {monotonicQuorum} from './audit-policy-time-rollback-v126.test.mjs';
// Host policy revision may only advance; older policy snapshots are rejected within this process.
export function revisionQuorum(check=monotonicQuorum()){let high=-1;return Object.freeze({verify(records,policy,revision,expected,now){if(!Number.isSafeInteger(revision)||revision<0||revision<high||policy?.revision!==revision)return false;high=revision;return check.verify(records,policy,revision,expected,now)}})}
test('policy revision rollback rejected',()=>{const q=revisionQuorum({verify:()=>true});assert(q.verify([],{revision:3},3,{},0));assert(!q.verify([],{revision:2},2,{},1))});
test('mismatched policy does not advance revision',()=>{const q=revisionQuorum({verify:()=>true});assert(!q.verify([],{revision:2},3,{},0));assert(q.verify([],{revision:2},2,{},1))});
test('default verification rejects unsigned records',()=>assert(!revisionQuorum().verify([],{revision:1},1,{},1)));
