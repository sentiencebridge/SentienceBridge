import {test} from 'node:test';import assert from 'node:assert/strict';import {groups} from './independence-v105.mjs';import {createHash} from 'node:crypto';
export const digest=(scope,epoch,r)=>createHash('sha256').update(JSON.stringify(['lineage-v1',scope,epoch,r.id,r.parents])).digest('hex');
export function scopedLineage(scope,epoch,rows,claims,approved){try{if(typeof scope!=='string'||!scope||!Number.isSafeInteger(epoch)||epoch<0||!(approved instanceof Map)||!Array.isArray(rows)||rows.length>128||rows.some(r=>r.scope!==scope||approved.get(r.id)!==digest(scope,epoch,r)))return null;return groups(rows,claims)}catch{return null}}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:['a']},{scope:'lab',id:'c',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)]));
test('approved independent groups',()=>assert.equal(scopedLineage('lab',1,rows,['b','c'],a).length,2));
test('approval cannot cross scope or epoch',()=>{assert.equal(scopedLineage('lab',2,rows,['a'],a),null);assert.equal(scopedLineage('other',1,rows.map(r=>({...r,scope:'other'})),['a'],a),null)});
test('modified ancestry rejected',()=>assert.equal(scopedLineage('lab',1,[rows[0],{...rows[1],parents:[]},rows[2]],['a','b'],a),null));
