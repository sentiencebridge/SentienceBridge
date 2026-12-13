import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';
// Deterministic session-scoped digest of immutable review manifest digests.
// This is binding only, not authorization or cryptographic authenticity.
export function sessionDigest(id,entries){if(typeof id!=='string'||!id||id.length>128||!Array.isArray(entries)||!entries.length||entries.length>64||entries.some(e=>!e||typeof e.scope!=='string'||!e.scope||e.scope.length>128||typeof e.sha256!=='string'||!/^[a-f0-9]{64}$/.test(e.sha256))||new Set(entries.map(e=>e.scope)).size!==entries.length)throw Error('bounds');return createHash('sha256').update(JSON.stringify([id,entries.map(e=>[e.scope,e.sha256]).sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:0)])).digest('hex')}
const a={scope:'W',sha256:'a'.repeat(64)},b={scope:'X',sha256:'b'.repeat(64)};
test('order invariant',()=>assert.equal(sessionDigest('s',[a,b]),sessionDigest('s',[b,a])));
test('session substitution changes digest',()=>assert.notEqual(sessionDigest('s',[a]),sessionDigest('t',[a])));
test('duplicate scope rejected',()=>assert.throws(()=>sessionDigest('s',[a,a])));
