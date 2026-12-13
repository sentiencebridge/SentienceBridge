import {test} from 'node:test';import assert from 'node:assert/strict';import {strictReview} from './claim-boundary-v111.mjs';
// Attestation timestamps must be assigned by a trusted verifier, never a claimant.
export function expiringReview(records,claims,now,attestations,maxAge=60){const fail={reviewRequired:true,reason:'invalid_attestation_time',authority:false};if(!Number.isFinite(now)||!Number.isFinite(maxAge)||maxAge<=0||!Array.isArray(attestations)||attestations.length>64||attestations.some(a=>!a||!Number.isFinite(a.verifiedAt)||a.verifiedAt>now||now-a.verifiedAt>maxAge))return fail;return strictReview(records,claims,now,attestations);}
const r=[{id:'a',parents:[],observedAt:10},{id:'b',parents:[],observedAt:11}],c=r.map(x=>({id:x.id,position:'support'})),a=[{id:'a',sourceGroup:'one',verifiedAt:12},{id:'b',sourceGroup:'two',verifiedAt:12}];
test('fresh independent attestations accepted for review',()=>assert.equal(expiringReview(r,c,13,a).reviewRequired,false));
test('stale or future attestations rejected',()=>{for(const t of [-100,14,NaN])assert.equal(expiringReview(r,c,13,[a[0],{...a[1],verifiedAt:t}]).reviewRequired,true)});
test('same source remains dependent',()=>assert.equal(expiringReview(r,c,13,[a[0],{...a[1],sourceGroup:'one'}]).reviewRequired,true));
