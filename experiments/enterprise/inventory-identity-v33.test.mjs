import {strictReview} from './inventory-identity-v33.mjs';import {test} from 'node:test';import assert from 'node:assert/strict';
const h='product,serial,location\nP1,001,A\n',m={first:{snapshot:'S',session:'1',counter:'A',covered:['A']},second:{snapshot:'S',session:'2',counter:'B',covered:['A']}};
test('strict identities preserve valid report',()=>assert.equal(strictReview(h,h,h,m).rows[0].serial,'001'));
test('whitespace alias fails closed',()=>assert.throws(()=>strictReview(h,h,h,{...m,second:{...m.second,counter:'A '}})));
test('duplicate coverage fails closed',()=>assert.throws(()=>strictReview(h,h,h,{...m,second:{...m.second,covered:['A','A']}})));
test('exact repeated counter withheld',()=>assert.equal(strictReview(h,h,h,{...m,second:{...m.second,counter:'A'}}).status,'review_independence'));
