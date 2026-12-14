import {test} from 'node:test';import assert from 'node:assert/strict';import {purposeQuorum} from './independent-purpose-v135.test.mjs';import {digest} from './independent-scoped-v133.test.mjs';
export function revocableQuorum(hostPurpose){let revoked=false;return Object.freeze({revoke(){revoked=true},check(...args){return !revoked&&purposeQuorum(...args,hostPurpose)}})}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)])),args=['lab',1,'review',rows,['a','b'],a,2];
test('revocation permanent for instance',()=>{const q=revocableQuorum(()=>true);assert(q.check(...args));q.revoke();assert(!q.check(...args))});
test('host authorization checked each use',()=>{let allowed=true;const q=revocableQuorum(()=>allowed);assert(q.check(...args));allowed=false;assert(!q.check(...args))});
test('independent sessions remain separate',()=>{const a=revocableQuorum(()=>true),b=revocableQuorum(()=>true);a.revoke();assert(b.check(...args))});
