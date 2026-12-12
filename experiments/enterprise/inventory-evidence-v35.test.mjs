import {test} from 'node:test';import assert from 'node:assert/strict';import {evidenceReview} from './inventory-evidence-v35.mjs';
const h='product,serial,location\n',m={first:{snapshot:'S',session:'1',counter:'A',covered:['A','B']},second:{snapshot:'S',session:'2',counter:'B',covered:['A','B']}};
test('wrong location exposes source evidence without adjustment',()=>{const r=evidenceReview(h+'P,001,A\n',h+'P,001,B\n',h+'P,001,B\n',m);assert.deepEqual(r.rows[0].locations,{expected:['A'],first:['B'],second:['B']});assert.equal(r.rows[0].adjustment_allowed,false);});
test('duplicates retained and missing count represented as empty',()=>{const r=evidenceReview(h+'P,001,A\n',h+'P,001,A\nP,001,A\n',h,m);assert.deepEqual(r.rows[0].locations,{expected:['A'],first:['A','A'],second:[]});assert.equal(r.rows[0].recount_agrees,false);});
test('conflicting coverage still withholds report',()=>assert.equal(evidenceReview(h,h+'P,001,C\n',h,m).status,'review_coverage_conflict'));
