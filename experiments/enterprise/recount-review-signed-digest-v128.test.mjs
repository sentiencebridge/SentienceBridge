import {test} from 'node:test';import assert from 'node:assert/strict';import {generateKeyPairSync,sign,verify} from 'node:crypto';import {sessionDigest} from './recount-session-binding-v125.test.mjs';
// Signature binds review digest and session to a trusted public key; does not authorize adjustments.
export function verifySignedReview(id,entries,signature,key){try{return typeof signature==='string'&&signature.length<=256&&verify(null,Buffer.from(JSON.stringify(['review-only',id,sessionDigest(id,entries)])),key,Buffer.from(signature,'base64'))}catch{return false}}
const e=[{scope:'A',sha256:'a'.repeat(64)}],k=generateKeyPairSync('ed25519'),sig=sign(null,Buffer.from(JSON.stringify(['review-only','s',sessionDigest('s',e)])),k.privateKey).toString('base64');
test('valid review signature',()=>assert(verifySignedReview('s',e,sig,k.publicKey)));
test('changed digest rejected',()=>assert(!verifySignedReview('s',[{...e[0],sha256:'b'.repeat(64)}],sig,k.publicKey)));
test('session substitution rejected',()=>assert(!verifySignedReview('t',e,sig,k.publicKey)));
