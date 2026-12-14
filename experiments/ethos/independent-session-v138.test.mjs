import {test} from 'node:test';import assert from 'node:assert/strict';import {expiringQuorum} from './independent-expiry-v137.test.mjs';import {digest} from './independent-scoped-v133.test.mjs';
export function scopedSession(scope,epoch,host,clock,ttl){const q=expiringQuorum(host,clock,ttl);return Object.freeze({revoke:q.revoke,check(s,e,...rest){return s===scope&&e===epoch&&q.check(s,e,...rest)}})}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)])),args=['review',rows,['a','b'],a,2];
test('bound scope and epoch',()=>{const q=scopedSession('lab',1,()=>true,()=>0,10);assert(q.check('lab',1,...args));assert(!q.check('lab',2,...args));assert(!q.check('other',1,...args))});
test('revocation closes session',()=>{const q=scopedSession('lab',1,()=>true,()=>0,10);q.revoke();assert(!q.check('lab',1,...args))});
test('expiry applies',()=>{let t=0;const q=scopedSession('lab',1,()=>true,()=>t,10);t=10;assert(!q.check('lab',1,...args))});
