import {test} from 'node:test';import assert from 'node:assert/strict';import {monotonicQuorum} from './audit-policy-time-rollback-v126.test.mjs';
// Failed verification cannot advance the accepted revision high-water mark.
export function committedQuorum(check=monotonicQuorum()){let high=-1;return Object.freeze({verify(records,policy,revision,expected,now){if(!Number.isSafeInteger(revision)||revision<0||revision<high||policy?.revision!==revision)return false;const ok=check.verify(records,policy,revision,expected,now)===true;if(ok)high=revision;return ok}})}
test('failed newer revision does not lock out valid current policy',()=>{const q=committedQuorum({verify:(_,p)=>p.ok});assert(q.verify([],{revision:2,ok:true},2,{},1));assert(!q.verify([],{revision:3,ok:false},3,{},2));assert(q.verify([],{revision:2,ok:true},2,{},3))});
test('accepted new revision blocks earlier policy',()=>{const q=committedQuorum({verify:()=>true});assert(q.verify([],{revision:4},4,{},1));assert(!q.verify([],{revision:3},3,{},2))});
test('unsigned default rejects',()=>assert(!committedQuorum().verify([],{revision:1},1,{},1)));
