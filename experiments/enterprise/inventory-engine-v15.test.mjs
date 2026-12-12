import test from 'node:test';import assert from 'node:assert/strict';import {report,parse} from './inventory-engine-v15.mjs';
const h='product,serial,location\n',e=h+'P1,001,A\nP1,002,B\n',a=h+'P1,001,A\n',b=a+'P1,003,B\n',m={first:{snapshot:'S1',session:'1',counter:'A',covered:['A','B']},second:{snapshot:'S1',session:'2',counter:'B',covered:['A','B']}};
test('recount, leading zeros, no adjustments',()=>{const r=report(e,a,b,m);assert.deepEqual(r.rows.map(x=>x.recount_agrees),[true,true,false]);assert.equal(r.rows[0].serial,'001');assert.ok(r.rows.every(x=>!x.adjustment_allowed));});
test('reject duplicate operator',()=>assert.equal(report(e,a,b,{...m,second:{...m.second,counter:'A'}}).status,'review_independence'));
test('reject malformed files',()=>{for(const x of [h+'=1,1,A\n',h+'P1,1,A,extra\n',h+'P1,,A\n'])assert.throws(()=>parse(x));});
test('uncounted is not absent',()=>assert.equal(report(e,a,b,{...m,second:{...m.second,covered:['A']}}).rows[1].recount_agrees,false));
test('duplicate counts withheld',()=>assert.equal(report(e,a,b+'P1,001,A\n',m).rows[0].recount_agrees,false));
