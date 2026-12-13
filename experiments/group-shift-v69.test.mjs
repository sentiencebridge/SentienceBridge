import test from 'node:test';import assert from 'node:assert/strict';import {validateShift} from './group-shift-v69.mjs';
const rows=(p,n=120,bad=0)=>Array.from({length:n},(_,i)=>({group:p+i,correct:i>=bad}));
test('separate group holdout supports fixed rule',()=>assert.equal(validateShift(rows('a'),rows('b'),[()=>true]).status,'supported_on_holdout'));
test('distribution shift withholds previously selected rule',()=>assert.equal(validateShift(rows('a'),rows('b',120,20),[()=>true]).status,'withhold_under_shift'));
test('same source cannot be reused as holdout',()=>assert.throws(()=>validateShift(rows('a'),rows('a'),[()=>true])));
test('insufficient calibration cannot authorize output',()=>assert.equal(validateShift(rows('a',1),rows('b'),[()=>true]).authority,false));
