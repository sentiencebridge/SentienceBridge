import {test} from 'node:test';import assert from 'node:assert/strict';import {reviewBatch} from './recount-review-batch-v121.test.mjs';import {reviewManifest} from './recount-manifest-v119.test.mjs';import {signManifest} from './recount-signature-v120.test.mjs';import {generateKeyPairSync} from 'node:crypto';
export function completeReview(entries,keys,expected){if(!Array.isArray(expected)||!expected.length||expected.length>64||new Set(expected).size!==expected.length||!Array.isArray(entries)||entries.length!==expected.length||!reviewBatch(entries,keys))return false;return expected.every(s=>entries.some(e=>e.scope===s))}
const k=generateKeyPairSync('ed25519'),m=reviewManifest([{warehouse:'W',location:'L',counter:'b'}],[],[],[]),a=signManifest(m,'W',k.privateKey),keys=new Map([['W',k.publicKey]]);
test('complete review verified',()=>assert(completeReview([a],keys,['W'])));
test('missing warehouse fails',()=>assert(!completeReview([a],keys,['W','X'])));
test('empty expected scope fails',()=>assert(!completeReview([],keys,[])));
