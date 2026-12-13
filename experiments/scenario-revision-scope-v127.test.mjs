import {test} from 'node:test';import assert from 'node:assert/strict';import {conflictAwareRevision} from './scenario-revision-conflict-v126.test.mjs';
// Only evidence from the selected experiment scope affects the posterior.
export function scopedRevision(prior,records,scope){if(typeof scope!=='string'||!scope||scope.length>128||!Array.isArray(records)||records.length>64||records.some(r=>!r||typeof r.scope!=='string'||!r.scope))throw Error('scope');return conflictAwareRevision(prior,records.filter(r=>r.scope===scope))}
test('other scope cannot change posterior',()=>assert(scopedRevision([.5,.5],[{scope:'a',id:'1',verified:true,likelihood:[.9,.1]},{scope:'b',id:'1',verified:true,likelihood:[.1,.9]}],'a').posterior[0]>.89));
test('empty scope rejected',()=>assert.throws(()=>scopedRevision([.5,.5],[],'')));
test('same scope conflict remains unresolved',()=>assert.equal(scopedRevision([.5,.5],[{scope:'a',id:'1',verified:true,likelihood:[.9,.1]},{scope:'a',id:'1',verified:true,likelihood:[.1,.9]}],'a').status,'conflict'));
