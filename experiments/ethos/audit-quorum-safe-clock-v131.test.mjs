import {test} from 'node:test';import assert from 'node:assert/strict';import {hostClockQuorum} from './audit-quorum-host-clock-v130.test.mjs';
export function safeClockQuorum(clock,check){let high=-Infinity;const q=hostClockQuorum(()=>{const now=clock();if(!Number.isFinite(now)||now<high)throw Error('clock');high=now;return now},check);return Object.freeze({verify(...args){try{return q.verify(...args)===true}catch{return false}}})}
test('verifier exception fails closed',()=>assert.equal(safeClockQuorum(()=>10,{verify(){throw Error('bad')}}).verify([],{},1,{}),false));
test('rollback after denied attempt cannot authorize stale window',()=>{let now=20;const q=safeClockQuorum(()=>now,{verify:(_r,_p,_v,_e,t)=>t<20});assert(!q.verify([],{},1,{}));now=10;assert(!q.verify([],{},1,{}))});
test('healthy increasing clock delegates',()=>{let now=10;const q=safeClockQuorum(()=>now,{verify:()=>true});assert(q.verify([],{},1,{}));now=11;assert(q.verify([],{},1,{}))});
