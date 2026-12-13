import {test} from 'node:test';import assert from 'node:assert/strict';import {restoreTrustedOnly} from './scenario-revision-trusted-only-v131.test.mjs';
// The prior is host supplied, never imported from the snapshot.
export function restoreAnchored(s,scope,prior,verify){return restoreTrustedOnly({...s,prior:structuredClone(prior)},scope,verify)}
const s={version:1,scope:'lab',prior:[.01,.99],records:[{scope:'lab',id:'a',verified:true,likelihood:[.9,.1]}]};
test('tampered serialized prior cannot affect result',()=>assert(restoreAnchored(s,'lab',[.5,.5],()=>true).result.posterior[0]>.89));
test('untrusted claims leave host prior intact',()=>assert.deepEqual(restoreAnchored(s,'lab',[.5,.5],()=>false).result.posterior,[.5,.5]));
test('foreign scope rejected',()=>assert.throws(()=>restoreAnchored(s,'other',[.5,.5],()=>true)));
