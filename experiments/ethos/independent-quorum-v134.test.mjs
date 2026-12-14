import {test} from 'node:test';import assert from 'node:assert/strict';import {scopedLineage,digest} from './independent-scoped-v133.test.mjs';
export function independentQuorum(scope,epoch,rows,claims,approved,minimum){if(!Number.isSafeInteger(minimum)||minimum<2||!Array.isArray(claims)||new Set(claims).size!==claims.length)return false;const g=scopedLineage(scope,epoch,rows,claims,approved);return Array.isArray(g)&&g.length>=minimum}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:['a']},{scope:'lab',id:'c',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)]));
test('shared ancestry cannot form quorum',()=>assert.equal(independentQuorum('lab',1,rows,['a','b'],a,2),false));
test('independent claims satisfy quorum',()=>assert(independentQuorum('lab',1,rows,['b','c'],a,2)));
test('duplicate claims and stale epochs rejected',()=>{assert(!independentQuorum('lab',1,rows,['a','a'],a,2));assert(!independentQuorum('lab',2,rows,['a','c'],a,2))});
