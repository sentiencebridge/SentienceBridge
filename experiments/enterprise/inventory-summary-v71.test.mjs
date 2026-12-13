import {test} from 'node:test';import assert from 'node:assert/strict';import {webcrypto} from 'node:crypto';import {provenanceReview} from './inventory-provenance-v54.mjs';import {queue} from './inventory-review-v19.mjs';import {verifiedSummary} from './inventory-summary-v68.mjs';
test('mixed coverage review cannot be reused after source or queue changes',async()=>{
 const h='product,serial,location\n',loc=Array.from({length:16},(_,i)=>'L'+i),rows=Array.from({length:640},(_,i)=>['P'+i%16,String(i).padStart(6,'0'),loc[i%16]].join(',')+'\n');
 const e=h+rows.join(''),a=h+rows.filter((_,i)=>i%16<8&&i!==0).join(''),b=a,m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:loc.slice(0,8)},second:{snapshot:'S',session:'2',counter:'B',covered:loc.slice(0,8)}});
 const x=await provenanceReview(e,a,b,m,webcrypto.subtle),r={...x,review_queue:queue(x).items};assert.ok(await verifiedSummary(r,e,a,b,m,webcrypto.subtle));
 assert.equal(await verifiedSummary(r,e,a+rows[0],b,m,webcrypto.subtle),null);
 assert.equal(await verifiedSummary({...r,review_queue:r.review_queue.slice(1)},e,a,b,m,webcrypto.subtle),null);
 console.log('INVENTORY_V71_STALE_REVIEW_PASS');
});
