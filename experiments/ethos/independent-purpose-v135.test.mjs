import {test} from 'node:test';import assert from 'node:assert/strict';import {independentQuorum} from './independent-quorum-v134.test.mjs';import {digest} from './independent-scoped-v133.test.mjs';
export function purposeQuorum(scope,epoch,purpose,rows,claims,approved,minimum,hostPurpose){if(typeof hostPurpose!=='function'||typeof purpose!=='string'||!purpose)return false;try{return hostPurpose(scope,epoch,purpose)===true&&independentQuorum(scope,epoch,rows,claims,approved,minimum)}catch{return false}}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)]));
test('quorum never substitutes for authorization',()=>assert(!purposeQuorum('lab',1,'export',rows,['a','b'],a,2,()=>false)));
test('approved purpose and lineage required',()=>assert(purposeQuorum('lab',1,'review',rows,['a','b'],a,2,(_s,_e,p)=>p==='review')));
test('host exception fails closed',()=>assert(!purposeQuorum('lab',1,'review',rows,['a','b'],a,2,()=>{throw Error('host')})));
