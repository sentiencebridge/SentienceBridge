import {test} from 'node:test';import assert from 'node:assert/strict';import {generateKeyPairSync,sign} from 'node:crypto';import {signedReviewLedger} from './recount-signed-once-v129.test.mjs';import {sessionDigest} from './recount-session-binding-v125.test.mjs';
// Host chooses current review epoch; signature binds epoch as part of the session identifier.
export function epochReview(key,epoch){if(typeof epoch!=='string'||!/^[a-zA-Z0-9_-]{1,32}$/.test(epoch))throw Error('epoch');const l=signedReviewLedger(key);return Object.freeze({consume(id,entries,signature){if(typeof id!=='string'||!/^[-_a-zA-Z0-9]{1,64}$/.test(id))return null;return l.consume(epoch+':'+id,entries,signature)}})}
const k=generateKeyPairSync('ed25519'),e=[{scope:'A',sha256:'a'.repeat(64)}],signature=sign(null,Buffer.from(JSON.stringify(['review-only','new:s',sessionDigest('new:s',e)])),k.privateKey).toString('base64');
test('current signed review works once',()=>{const l=epochReview(k.publicKey,'new');assert(l.consume('s',e,signature));assert.equal(l.consume('s',e,signature),null)});
test('old epoch cannot consume signature',()=>assert.equal(epochReview(k.publicKey,'old').consume('s',e,signature),null));
test('ambiguous session identifier rejected',()=>assert.equal(epochReview(k.publicKey,'new').consume('new:s',e,signature),null));
