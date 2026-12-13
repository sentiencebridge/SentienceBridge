import {test} from 'node:test';import assert from 'node:assert/strict';import {generateKeyPairSync,sign} from 'node:crypto';import {verifyApproval} from './request-binding-v117.test.mjs';
// Single-use verified approvals, independent of caller-controlled evidence IDs.
export function approvalLedger(key,limit=128){if(!Number.isInteger(limit)||limit<1||limit>1024)throw Error('limit');const used=new Set();return Object.freeze({consume(a,expected,now){if(used.size>=limit||!a||used.has(a.id)||!verifyApproval(a,key,expected,now))return false;used.add(a.id);return true}})}
const {publicKey,privateKey}=generateKeyPairSync('ed25519');const make=id=>{const a={id,scope:'lab',digest:'a'.repeat(64),expires:30};a.signature=sign(null,Buffer.from(JSON.stringify([a.id,a.scope,a.digest,a.expires])),privateKey).toString('base64');return a};
test('valid approval consumed once',()=>{const a=make('one'),l=approvalLedger(publicKey);assert(l.consume(a,a,20));assert(!l.consume(a,a,20))});
test('invalid expected scope does not consume approval',()=>{const a=make('one'),l=approvalLedger(publicKey);assert(!l.consume(a,{...a,scope:'other'},20));assert(l.consume(a,a,20))});
test('bounded ledger fails closed',()=>{const a=make('one'),b=make('two'),l=approvalLedger(publicKey,1);assert(l.consume(a,a,20));assert(!l.consume(b,b,20))});
