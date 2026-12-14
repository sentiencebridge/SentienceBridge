import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {assessHistory} from './scenario-revision-runtime-v151.mjs';
const make=p=>['a','b'].flatMap(g=>Array.from({length:300},(_,i)=>{let id=p+g+i;return {group:g,sampleId:id,streamId:id,originId:id,evidenceSha256:createHash('sha256').update(id).digest('hex'),confidence:.9,correct:true}}));
test('independent historical evidence returns advisory-only support',()=>{let r=assessHistory(make('c'),make('h'));assert.equal(r.action,'review-supported');assert.equal(r.guarantee,false)});
test('duplicate source or bad confidence cannot authorize',()=>{let c=make('c'),h=make('h');h[0].streamId=c[0].streamId;assert.equal(assessHistory(c,h).action,'abstain');h=make('h');h[0].confidence=2;assert.equal(assessHistory(c,h).action,'abstain')});
test('invalid input fails closed',()=>assert.equal(assessHistory(null,[]).action,'abstain'));
