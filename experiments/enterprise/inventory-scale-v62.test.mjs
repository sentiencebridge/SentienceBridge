import {test} from 'node:test';import assert from 'node:assert/strict';import {webcrypto} from 'node:crypto';import {provenanceReview} from './inventory-provenance-v54.mjs';import {queue} from './inventory-review-v19.mjs';import {verifyReview} from './inventory-verify-v58.mjs';
test('320 serials and reordered recounts preserve review-only decisions but not interchangeable source bytes',async()=>{
 const h='product,serial,location\n',loc=['A','B','C','D','E','F','G','H'];
 const rows=Array.from({length:320},(_,i)=>['P'+i%8,String(i).padStart(6,'0'),loc[i%8]].join(',')+'\n');
 const e=h+rows.join(''),a=h+rows.filter((_,i)=>i%17!==0).join(''),b=h+rows.filter((_,i)=>i%29!==0).reverse().join('');
 const m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:loc},second:{snapshot:'S',session:'2',counter:'B',covered:loc}});
 const r=await provenanceReview(e,a,b,m,webcrypto.subtle);assert.equal(r.status,'review_only');assert.equal(r.rows.length,320);assert.ok(r.rows.every(x=>x.adjustment_allowed===false));
 const report={...r,review_queue:queue(r).items};assert.equal(await verifyReview(report,e,a,b,m,webcrypto.subtle),true);assert.equal(await verifyReview(report,e,a,h+rows.filter((_,i)=>i%29!==0).join(''),m,webcrypto.subtle),false);
 console.log('INVENTORY_V62_SCALE_PASS 320 serials 8 locations order-bound provenance');
});