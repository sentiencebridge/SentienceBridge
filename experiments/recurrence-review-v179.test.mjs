import {test} from 'node:test';import assert from 'node:assert/strict';import {reviewRecurrence} from './recurrence-review-v179.mjs';
const rows=(offset)=>Array.from({length:3},(_,i)=>({id:String(offset+i),values:[offset+i,offset+i+1,2*offset+2*i+1,3*offset+3*i+2]}));
test('disjoint support, no unsupported training evidence',()=>{const a=rows(1),b=rows(10);assert.equal(reviewRecurrence([1,1,0],a,b).status,'review-supported');assert.equal(reviewRecurrence([1,1,0],[{...a[0],values:[1,2,4,6]},...a.slice(1)],b),null);assert.equal(reviewRecurrence([1,1,0],a,[b[0],{...b[0],id:'unique'},b[2]]),null);assert.equal(reviewRecurrence([1,1,0],a,b).authority,false)});

test('rank-deficient histories cannot identify coefficients',()=>{const rows=(offset)=>[1,2,3].map(i=>({id:String(offset+i),values:[offset+i,offset+i,offset+i,offset+i]}));assert.equal(reviewRecurrence([1,0,0],rows(0),rows(20)).reason,'underdetermined')});
