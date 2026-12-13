import {test} from 'node:test';import assert from 'node:assert/strict';import {webcrypto} from 'node:crypto';import {provenanceReview} from './inventory-provenance-v54.mjs';import {queue} from './inventory-review-v19.mjs';import {verifyReview} from './inventory-verify-v58.mjs';
test('synthetic multi-location recount retains exact serials and review-only provenance',async()=>{
 const h='product,serial,location\n',loc=['A','B','C','D'];
 const rows=Array.from({length:160},(_,i)=>['P'+i%4,String(i).padStart(5,'0'),loc[i%4]].join(',')+'\n');
 const e=h+rows.join(''),a=h+rows.filter((_,i)=>i%19!==0).join(''),b=h+rows.filter((_,i)=>i%23!==0).join('');
 const m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:loc},second:{snapshot:'S',session:'2',counter:'B',covered:loc}});
 const r=await provenanceReview(e,a,b,m,webcrypto.subtle);assert.equal(r.status,'review_only');assert.equal(r.rows.length,160);assert.ok(r.rows.every(x=>x.adjustment_allowed===false));assert.ok(r.rows.some(x=>x.serial==='00000'));
 const report={...r,review_queue:queue(r).items};assert.equal(await verifyReview(report,e,a,b,m,webcrypto.subtle),true);assert.equal(await verifyReview(report,e,b,a,m,webcrypto.subtle),false);
 console.log('INVENTORY_V61_SCALE_PASS 160 serials 4 locations review only');
});
