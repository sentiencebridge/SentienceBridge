import test from 'node:test';import assert from 'node:assert/strict';import {webcrypto} from 'node:crypto';import {provenanceReview} from './inventory-provenance-v54.mjs';import {queue} from './inventory-review-v19.mjs';import {verifiedSummary} from './inventory-summary-v68.mjs';
test('independent recount disagreement remains review only and cannot be erased',async()=>{
 const h='product,serial,location\n',loc=Array.from({length:16},(_,i)=>'L'+i),rows=Array.from({length:640},(_,i)=>['P'+i%16,String(i).padStart(6,'0'),loc[i%16]].join(',')+'\n');
 const e=h+rows.join(''),a=h+rows.slice(1).join(''),b=e,m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:loc},second:{snapshot:'S',session:'2',counter:'B',covered:loc}});
 const x=await provenanceReview(e,a,b,m,webcrypto.subtle),r={...x,review_queue:queue(x).items};const s=await verifiedSummary(r,e,a,b,m,webcrypto.subtle);assert.ok(s);assert.equal(s.records,640);assert.equal(s.counts.recount_disagreement,1);assert.equal(s.adjustment_allowed,false);
 assert.equal(await verifiedSummary({...r,review_queue:[]},e,a,b,m,webcrypto.subtle),null);assert.equal(await verifiedSummary(r,e,b,b,m,webcrypto.subtle),null);
 console.log('INVENTORY_V72_INDEPENDENT_RECOUNT_PASS');
});
