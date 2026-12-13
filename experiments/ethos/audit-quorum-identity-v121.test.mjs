import {test} from 'node:test';import assert from 'node:assert/strict';import {boundedQuorum} from './audit-quorum-boundary-v120.test.mjs';
// Reject duplicate signer claims before validation; independent groups remain host-defined.
export function distinctQuorum(records,policies,expected,now){if(!Array.isArray(records)||records.length>64||records.some(r=>!r||typeof r.signer!=='string'||!r.signer||r.signer.length>128))return false;return new Set(records.map(r=>r.signer)).size===records.length&&boundedQuorum(records,policies,expected,now)}
test('duplicate claims fail closed',()=>assert(!distinctQuorum([{signer:'a'},{signer:'a'}],new Map(),{},1)));
test('empty signer rejected',()=>assert(!distinctQuorum([{signer:''},{signer:'b'}],new Map(),{},1)));
test('missing policy fails closed',()=>assert(!distinctQuorum([{signer:'a',approval:{}},{signer:'b',approval:{}}],new Map(),{id:'a',scope:'b'},1)));
