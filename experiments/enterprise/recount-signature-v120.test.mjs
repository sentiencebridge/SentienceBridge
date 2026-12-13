import {test} from 'node:test';import assert from 'node:assert/strict';import {generateKeyPairSync,sign,verify} from 'node:crypto';import {reviewManifest,verifyManifest} from './recount-manifest-v119.test.mjs';
// Authenticity requires a trusted public key, not merely a checksum.
const payload=m=>Buffer.from(JSON.stringify([m.sha256,m.scope,m.adjustment_allowed]));
export function signManifest(m,scope,key){if(!verifyManifest(m)||typeof scope!=='string'||!scope||scope.length>128)throw Error('manifest');const r={...m,scope};return {...r,signature:sign(null,payload(r),key).toString('base64')}}
export function verifySignedManifest(m,scope,key){try{return verifyManifest(m)&&m.scope===scope&&typeof m.signature==='string'&&m.signature.length<=256&&verify(null,payload(m),key,Buffer.from(m.signature,'base64'))}catch{return false}}
const {publicKey,privateKey}=generateKeyPairSync('ed25519');const a=[{warehouse:'W',location:'L',counter:'b'}],r={warehouse:'W',location:'L',counter:'a',product:'0001',serial:'01'};const m=reviewManifest(a,[r],[],[]);
test('signed review export verifies',()=>assert(verifySignedManifest(signManifest(m,'W',privateKey),'W',publicKey)));
test('scope substitution fails',()=>assert(!verifySignedManifest(signManifest(m,'W',privateKey),'X',publicKey)));
test('wrong signer rejected',()=>assert(!verifySignedManifest(signManifest(m,'W',privateKey),'W',generateKeyPairSync('ed25519').publicKey)));
