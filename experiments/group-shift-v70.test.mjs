import test from 'node:test';import assert from 'node:assert/strict';import {revisePolicy} from './group-shift-v70.mjs';
const rows=(p,bad=0)=>Array.from({length:120},(_,i)=>({group:p+i,correct:i>=bad}));
test('failed shift stays withheld if recovery fails',()=>assert.equal(revisePolicy(rows('a'),rows('b',20),rows('c',20),[()=>true]).status,'remain_withheld'));
test('fresh recovery is support only, not execution authority',()=>{const r=revisePolicy(rows('a'),rows('b',20),rows('c'),[()=>true]);assert.equal(r.status,'recovery_support_only');assert.equal(r.authority,false);});
test('reuse of failed data is rejected',()=>assert.throws(()=>revisePolicy(rows('a'),rows('b',20),rows('b'),[()=>true])));
