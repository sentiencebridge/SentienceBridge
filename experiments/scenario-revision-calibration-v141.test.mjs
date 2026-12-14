import {test} from 'node:test';import assert from 'node:assert/strict';import {evaluateCoverage} from './scenario-revision-calibration-v140.test.mjs';
export function assess(calibration,held,min=10){if(!Number.isSafeInteger(min)||min<1)throw Error('support');const r=evaluateCoverage(calibration,held);return {...r,insufficient:r.groups.filter(g=>g.accepted<min).map(g=>g.group),eligible:r.worstRisk!==null&&r.worstRisk<=.1&&r.groups.every(g=>g.accepted>=min)}}
const good=Array.from({length:20},()=>({confidence:.9,correct:true})),c=new Map([['a',good],['b',good]]);
test('one lucky answer is insufficient',()=>assert(!assess(c,new Map([['a',good],['b',good.slice(0,1)]])).eligible));
test('supported groups eligible',()=>assert(assess(c,c).eligible));
test('bad held group fails',()=>assert(!assess(c,new Map([['a',good],['b',good.map(r=>({...r,correct:false}))]])).eligible));
