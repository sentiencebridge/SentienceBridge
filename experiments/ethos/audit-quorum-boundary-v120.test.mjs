import {test} from 'node:test';import assert from 'node:assert/strict';import {auditQuorum} from './audit-quorum-v119.test.mjs';
// Reject malformed requests before entering the signature verification layer.
export function boundedQuorum(records,policies,expected,now){if(!Array.isArray(records)||records.length<2||records.length>64||!expected||typeof expected.id!=='string'||!expected.id||expected.id.length>128||typeof expected.scope!=='string'||!expected.scope||expected.scope.length>128||!Number.isFinite(now)||records.some(r=>!r||typeof r.signer!=='string'||!r.approval))return false;try{return auditQuorum(records,policies,expected,now)}catch{return false}}
test('null records fail closed',()=>assert(!boundedQuorum([null,null],new Map(),{id:'a',scope:'b'},1)));
test('oversized batch rejected',()=>assert(!boundedQuorum(Array(65).fill({}),new Map(),{id:'a',scope:'b'},1)));
test('invalid time rejected',()=>assert(!boundedQuorum([{},{}],new Map(),{id:'a',scope:'b'},NaN)));
