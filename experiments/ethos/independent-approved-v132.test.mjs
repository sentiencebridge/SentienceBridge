import {test} from 'node:test';import assert from 'node:assert/strict';import {groups} from './independence-v105.mjs';import {createHash} from 'node:crypto';
const digest=r=>createHash('sha256').update(JSON.stringify([r.id,r.parents])).digest('hex');
export function independentApproved(records,claims,approved){try{if(!(approved instanceof Map)||!Array.isArray(records)||records.some(r=>approved.get(r.id)!==digest(r)))return null;return groups(records,claims)}catch{return null}}
const rows=[{id:'a',parents:[]},{id:'b',parents:['a']},{id:'c',parents:[]}],approved=new Map(rows.map(r=>[r.id,digest(r)]));
test('shared ancestry counts once',()=>assert.equal(independentApproved(rows,['a','b','c'],approved).length,2));
test('tampered parent edges fail closed',()=>assert.equal(independentApproved([rows[0],{id:'b',parents:[]},rows[2]],['a','b'],approved),null));
test('missing provenance approval rejected',()=>assert.equal(independentApproved(rows,['a'],new Map()),null));
