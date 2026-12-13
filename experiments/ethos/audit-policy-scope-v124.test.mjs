import {test} from 'node:test';import assert from 'node:assert/strict';import {currentQuorum} from './audit-quorum-revocation-v123.test.mjs';
// Host-supplied policy is bound to one request scope.
export function scopedQuorum(records,policy,revision,expected,now){if(!expected||typeof expected.scope!=='string'||!expected.scope||policy?.scope!==expected.scope)return false;return currentQuorum(records,policy,revision,expected,now)}
test('different scope rejected',()=>assert(!scopedQuorum([],{scope:'a',revision:1,keys:new Map()},1,{scope:'b'},0)));
test('empty scope rejected',()=>assert(!scopedQuorum([],{scope:'',revision:1,keys:new Map()},1,{scope:''},0)));
test('missing expected request rejected',()=>assert(!scopedQuorum([],null,1,null,0)));
