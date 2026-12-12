import test from 'node:test';import assert from 'node:assert/strict';import {queue} from './inventory-review-v18.mjs';import {report} from './inventory-engine-v15.mjs';
const h='product,serial,location\n',e=h+'P1,001,A\nP1,002,B\nP1,003,A\n',a=h+'P1,001,A\nP1,001,B\nP1,003,A\n',b=h+'P1,001,A\nP1,003,A\n',m={first:{snapshot:'S1',session:'1',counter:'A',covered:['A','B']},second:{snapshot:'S1',session:'2',counter:'B',covered:['A','B']}};
test('prioritize duplicate and retain consistent discrepancy',()=>{const r=queue(report(e,a,b,m));assert.deepEqual(r.items.map(x=>[x.serial,x.reason]),[['001','duplicate'],['002','consistent_discrepancy']]);assert.ok(r.items.every(x=>!x.adjustment_allowed));});
test('invalid report withheld',()=>assert.deepEqual(queue({status:'review_independence',rows:[]}),{status:'review',items:[]}));
test('do not mutate source',()=>{const r=report(e,a,b,m),before=JSON.stringify(r);queue(r);assert.equal(JSON.stringify(r),before);});
