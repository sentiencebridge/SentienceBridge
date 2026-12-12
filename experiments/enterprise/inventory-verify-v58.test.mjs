import {test} from 'node:test';import assert from 'node:assert/strict';import {webcrypto} from 'node:crypto';import {provenanceReview} from './inventory-provenance-v37.mjs';import {queue} from './inventory-review-v19.mjs';import {verifyReview} from './inventory-verify-v58.mjs';
const h='product,serial,location\n',a=h+'P,001,A\n',m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:['A']},second:{snapshot:'S',session:'2',counter:'B',covered:['A']}}),s=webcrypto.subtle;
async function fixture(){const r=await provenanceReview(a,h,a,m,s);return {...r,review_queue:queue(r).items};}
test('recomputed report verifies regardless of key order',async()=>{const r=await fixture();assert.equal(await verifyReview(Object.fromEntries(Object.entries(r).reverse()),a,h,a,m,s),true);});
test('modified location or authorization rejected',async()=>{const r=await fixture();r.rows[0].adjustment_allowed=true;assert.equal(await verifyReview(r,a,h,a,m,s),false);});
test('changed source and partial report rejected',async()=>{const r=await fixture();assert.equal(await verifyReview(r,a,a,a,m,s),false);delete r.review_queue;assert.equal(await verifyReview(r,a,h,a,m,s),false);});

test('undefined added field and inherited report rejected',async()=>{const r=await fixture();assert.equal(await verifyReview({...r,extra:undefined},a,h,a,m,s),false);assert.equal(await verifyReview(Object.create(r),a,h,a,m,s),false);});

test('sparse array with extra property cannot masquerade as complete report',async()=>{const r=await fixture();delete r.rows[0];r.rows.extra=true;assert.equal(await verifyReview(r,a,h,a,m,s),false);});

test('non-JSON properties and accessors fail closed',async()=>{for(const type of ['hidden','symbol','accessor']){const r=await fixture();if(type==='hidden')Object.defineProperty(r,'hidden',{value:true});if(type==='symbol')r[Symbol('extra')]=true;if(type==='accessor'){const v=r.status;Object.defineProperty(r,'status',{enumerable:true,get:()=>v});}assert.equal(await verifyReview(r,a,h,a,m,s),false);}});
