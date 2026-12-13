import {test} from 'node:test';import assert from 'node:assert/strict';import {verifySignedManifest} from './recount-signature-v120.test.mjs';import {generateKeyPairSync} from 'node:crypto';import {reviewManifest} from './recount-manifest-v119.test.mjs';import {signManifest} from './recount-signature-v120.test.mjs';
export function reviewBatch(entries,keys){if(!Array.isArray(entries)||entries.length>64||!(keys instanceof Map))return false;const seen=new Set();return entries.every(e=>{if(!e||typeof e.scope!=='string'||seen.has(e.scope)||!keys.has(e.scope)||!verifySignedManifest(e,e.scope,keys.get(e.scope)))return false;seen.add(e.scope);return true})}
const k=generateKeyPairSync('ed25519'),m=reviewManifest([{warehouse:'W',location:'L',counter:'b'}],[],[],[]),a=signManifest(m,'W',k.privateKey),keys=new Map([['W',k.publicKey]]);
test('valid signed batch',()=>assert(reviewBatch([a],keys)));
test('duplicate warehouse scope rejected',()=>assert(!reviewBatch([a,a],keys)));
test('unknown signer scope rejected',()=>assert(!reviewBatch([a],new Map())));
