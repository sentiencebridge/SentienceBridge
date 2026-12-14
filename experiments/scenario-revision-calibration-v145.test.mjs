import {test} from 'node:test';import assert from 'node:assert/strict';import {assess} from './scenario-revision-calibration-v141.test.mjs';
export function independentAssessment(cal,held){
 const fail=()=>({action:'abstain',eligible:false,guarantee:false});
 if(!(cal instanceof Map)||!(held instanceof Map)||cal.size<1||cal.size>32||cal.size!==held.size||[...cal.keys()].some(k=>!held.has(k)))return fail();
 const ids=new Set();for(const m of [cal,held])for(const rows of m.values()){if(!Array.isArray(rows)||rows.length>10000)return fail();for(const r of rows){if(typeof r?.sampleId!=='string'||!r.sampleId.length||r.sampleId.length>128||ids.has(r.sampleId)||typeof r.correct!=='boolean'||!Number.isFinite(r.confidence)||r.confidence<0||r.confidence>1)return fail();ids.add(r.sampleId)}}
 const r=assess(cal,held);const groups=r.groups.map(g=>({...g,simultaneousUpper:g.accepted?Math.min(1,g.risk+Math.sqrt(Math.log(cal.size/.05)/(2*g.accepted))):null}));
 return {...r,groups,action:r.eligible&&groups.every(g=>g.simultaneousUpper!==null&&g.simultaneousUpper<=.1)?'review-supported':'abstain',guarantee:false,assumption:'independent held rows; fixed calibration threshold; advisory only'};
}
const good=(prefix,n)=>Array.from({length:n},(_,i)=>({sampleId:prefix+i,confidence:.9,correct:true}));
const map=(prefix,n)=>new Map([['a',good(prefix+'a',n)],['b',good(prefix+'b',n)]]);
test('identical sample IDs never qualify as independent',()=>assert.equal(independentAssessment(map('x',300),map('x',300)).action,'abstain'));
test('small perfect samples fail simultaneous risk bound',()=>assert.equal(independentAssessment(map('c',20),map('h',20)).action,'abstain'));
test('large independent samples may support advisory review',()=>assert.equal(independentAssessment(map('c',300),map('h',300)).action,'review-supported'));
test('missing group fails closed',()=>assert.equal(independentAssessment(map('c',300),new Map([['a',good('h',300)]])).action,'abstain'));
