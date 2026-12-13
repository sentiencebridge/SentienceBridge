import {test} from 'node:test';import assert from 'node:assert/strict';import {uniqueKeyQuorum} from './audit-key-boundary-v122.test.mjs';
// Trusted host policy snapshot must match the current revision; stale keys cannot authorize.
export function currentQuorum(records,policy,revision,expected,now){if(!policy||!Number.isSafeInteger(revision)||revision<0||policy.revision!==revision||!(policy.keys instanceof Map))return false;return uniqueKeyQuorum(records,policy.keys,expected,now)}
test('stale policy rejected',()=>assert(!currentQuorum([],{revision:1,keys:new Map()},2,{},0)));
test('missing revision rejected',()=>assert(!currentQuorum([],{keys:new Map()},undefined,{},0)));
test('invalid policy rejected',()=>assert(!currentQuorum([],{revision:1,keys:{}},1,{},0)));
