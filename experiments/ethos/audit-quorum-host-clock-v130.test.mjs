import {test} from 'node:test';import assert from 'node:assert/strict';import {committedQuorum} from './audit-quorum-revision-commit-v129.test.mjs';
export function hostClockQuorum(clock,check=committedQuorum()){return Object.freeze({verify(records,policy,revision,expected){let now;try{now=clock()}catch{return false}return Number.isFinite(now)&&check.verify(records,policy,revision,expected,now)===true}})}
test('caller time cannot override host clock',()=>assert(!hostClockQuorum(()=>30,{verify:(_r,_p,_v,_e,t)=>t<20}).verify([],{},1,{},1)));
test('trusted current time reaches verifier',()=>assert(hostClockQuorum(()=>10,{verify:(_r,_p,_v,_e,t)=>t===10}).verify([],{},1,{})));
test('clock failure rejects',()=>assert(!hostClockQuorum(()=>{throw Error()}).verify([],{},1,{})));
