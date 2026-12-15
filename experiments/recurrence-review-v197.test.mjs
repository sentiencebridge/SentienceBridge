import './recurrence-review-v196.test.mjs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {reviewModular} from './recurrence-review-v197.mjs';
const make=(k,d)=>Array.from({length:4},(_,i)=>({id:'row'+(k+i),values:Array.from({length:12},(_,j)=>(k+i+d*j)%101)}));
test('all 101 additive steps including wraparound and zero',()=>{
 for(let d=0;d<101;d++){
  const a=make(0,d),b=make(40,d),r=reviewModular(a,b,101);
  assert.equal(r.delta,d);assert.equal(r.exact,4);assert.equal(r.authority,false);
  b[0].values[11]=(b[0].values[11]+1)%101;
  assert.equal(reviewModular(a,b,101).status,'abstain');
 }
});
test('duplicate starts and missing values never support the rule',()=>{
 const a=make(0,7),b=make(40,7);
 assert.equal(reviewModular(a,a,101),null);
 assert.equal(reviewModular(a,a.map(r=>({...r,id:r.id+'x'})),101),null);
 delete b[1].values[3];assert.equal(reviewModular(a,b,101),null);
});
