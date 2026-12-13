import {test} from 'node:test';import assert from 'node:assert/strict';import {reviewRecounts} from './recount-review-v113.mjs';
// Explain discrepancies without applying stock adjustments.
export function recountDelta(assigned,original,recount){return reviewRecounts(assigned,original,recount).map(t=>{const count=new Map();const add=(r,n)=>{if(r.warehouse!==t.warehouse||r.location!==t.location)return;const k=JSON.stringify([r.product,r.serial]);count.set(k,(count.get(k)||0)+n);};for(const r of original)add(r,-1);for(const r of recount)add(r,1);return {...t,deltas:t.status==='pending'?[]:[...count].filter(([,n])=>n!==0).map(([k,delta])=>{const [product,serial]=JSON.parse(k);return {product,serial,delta};})};});}
const a=[{warehouse:'W1',location:'A',counter:'b'}],r={warehouse:'W1',location:'A',product:'0001',serial:'0007',counter:'a'},s={...r,counter:'b'};
test('preserves leading zero identifiers and explains mismatch',()=>assert.deepEqual(recountDelta(a,[r],[{...s,serial:'0008'}])[0].deltas,[{product:'0001',serial:'0007',delta:-1},{product:'0001',serial:'0008',delta:1}]));
test('pending is not a confirmed shortage',()=>assert.deepEqual(recountDelta(a,[r],[])[0].deltas,[]));
test('no adjustment authority',()=>assert.equal(recountDelta(a,[r],[s])[0].adjustment_allowed,false));
