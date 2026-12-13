import {test} from 'node:test';import assert from 'node:assert/strict';import {scopedQuorum} from './audit-policy-scope-v124.test.mjs';
export function timelyQuorum(records,policy,revision,expected,now){if(!Number.isFinite(now)||!Number.isFinite(policy?.issued)||!Number.isFinite(policy?.expires)||policy.expires<=policy.issued||policy.expires-policy.issued>86400||now<policy.issued||now>=policy.expires)return false;return scopedQuorum(records,policy,revision,expected,now)}
test('expired policy fails',()=>assert(!timelyQuorum([],{issued:0,expires:10},1,{},10)));
test('future policy fails',()=>assert(!timelyQuorum([],{issued:20,expires:30},1,{},10)));
test('unbounded policy fails',()=>assert(!timelyQuorum([],{issued:0,expires:1000000},1,{},1)));
