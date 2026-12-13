import {test} from 'node:test';import assert from 'node:assert/strict';import {generateKeyPairSync,sign,verify} from 'node:crypto';
// Separate host approval signature binds review ID, scope, digest and expiry.
const payload=r=>Buffer.from(JSON.stringify([r.id,r.scope,r.digest,r.expires]));
export function verifyApproval(r,key,expected,now){try{return !!r&&typeof r.id==='string'&&r.id===expected.id&&r.scope===expected.scope&&r.digest===expected.digest&&/^[a-f0-9]{64}$/.test(r.digest)&&Number.isFinite(now)&&Number.isFinite(r.expires)&&r.expires>=now&&r.expires-now<=60&&typeof r.signature==='string'&&r.signature.length<=256&&verify(null,payload(r),key,Buffer.from(r.signature,'base64'))}catch{return false}}
const {publicKey,privateKey}=generateKeyPairSync('ed25519');const r={id:'one',scope:'lab',digest:'a'.repeat(64),expires:30};r.signature=sign(null,payload(r),privateKey).toString('base64');
test('valid request-bound approval',()=>assert(verifyApproval(r,publicKey,r,20)));
test('different request ID rejected',()=>assert(!verifyApproval(r,publicKey,{...r,id:'two'},20)));
test('expired or altered approval rejected',()=>{assert(!verifyApproval(r,publicKey,r,31));assert(!verifyApproval({...r,expires:40},publicKey,r,20))});
