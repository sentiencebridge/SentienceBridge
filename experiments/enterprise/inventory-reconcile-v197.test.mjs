import './inventory-reconcile-v196.test.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {reconcile} from './inventory-reconcile-v183.mjs';
import {recountAt} from './inventory-reconcile-v197.mjs';
const head='product,serial,location\n',a=head+'P,001,A01\nP,002,A010\nP,003,A01\nP,003,B | C\nP,004,A01\n';
const b=head+'P,001,B02\nP,004,A01\nP,900,A01\n',r=reconcile(a,b);
test('recount isolates exact locations and distinguishes moves and duplicates',()=>{
 const pin=JSON.stringify(r),x=recountAt(r,a,b,' A01 ');
 assert.deepEqual(x.rows.map(y=>y.serial),['001','003','900']);
 assert.equal(x.applied,false);assert.equal(x.rows[0].expectedHere,true);
 assert.equal(x.rows[2].countedHere,true);
 assert.equal(recountAt(r,a,b,'B').rows.length,0);
 assert.equal(recountAt(r,a,b,'B | C').rows.length,1);
 assert.equal(recountAt(r,a,b,'B02').rows[0].serial,'001');
 assert.equal(JSON.stringify(r),pin);
});
test('changed counts, edited receipts and blank locations rejected',()=>{
 assert.throws(()=>recountAt(r,a,b.replace('900','901'),'A01'));
 assert.throws(()=>recountAt({...r,issues:[]},a,b,'A01'));
 assert.equal(recountAt(r,a,b,'  '),null);
});
