import {test} from 'node:test';import assert from 'node:assert/strict';import {attestedDelta} from './recount-attested-v116.test.mjs';
// Immutable export rows; identifiers remain strings, review never changes stock.
export function reviewRows(a,o,r,e){const x=attestedDelta(a,o,r,e);return x.flatMap(t=>t.deltas.length?t.deltas.map(d=>({warehouse:t.warehouse,location:t.location,status:t.status,product:d.product,serial:d.serial,delta:d.delta,adjustment_allowed:false})): [{warehouse:t.warehouse,location:t.location,status:t.status,product:null,serial:null,delta:null,adjustment_allowed:false}])}
const a=[{warehouse:'W',location:'L',counter:'b'}],r={warehouse:'W',location:'L',counter:'a',product:'0001',serial:'01'};
test('leading zeros preserved in review export',()=>assert.deepEqual(reviewRows(a,[r],[],[{warehouse:'W',location:'L',counter:'b',pass:'recount'}])[0],{warehouse:'W',location:'L',status:'discrepancy_review',product:'0001',serial:'01',delta:-1,adjustment_allowed:false}));
test('pending export has no implied shortage',()=>assert.equal(reviewRows(a,[r],[],[])[0].delta,null));
test('export does not mutate inputs',()=>{const before=JSON.stringify([a,r]);reviewRows(a,[r],[],[]);assert.equal(JSON.stringify([a,r]),before)});
