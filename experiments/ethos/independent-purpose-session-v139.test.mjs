import {test} from 'node:test';import assert from 'node:assert/strict';import {scopedSession} from './independent-session-v138.test.mjs';import {digest} from './independent-scoped-v133.test.mjs';
export function purposeSession(scope,epoch,purpose,host,clock,ttl){if(typeof purpose!=='string'||!purpose)throw Error('purpose');const q=scopedSession(scope,epoch,host,clock,ttl);return Object.freeze({revoke:q.revoke,check(s,e,p,...rest){return p===purpose&&q.check(s,e,p,...rest)}})}
const rows=[{scope:'lab',id:'a',parents:[]},{scope:'lab',id:'b',parents:[]}],a=new Map(rows.map(r=>[r.id,digest('lab',1,r)])),args=[rows,['a','b'],a,2];
test('a review session cannot authorize export',()=>{const q=purposeSession('lab',1,'review',()=>true,()=>0,10);assert(q.check('lab',1,'review',...args));assert(!q.check('lab',1,'export',...args))});
test('revocation still dominates',()=>{const q=purposeSession('lab',1,'review',()=>true,()=>0,10);q.revoke();assert(!q.check('lab',1,'review',...args))});
