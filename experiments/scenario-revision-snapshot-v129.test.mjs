import {test} from 'node:test';import assert from 'node:assert/strict';import {scopedRevision} from './scenario-revision-scope-v127.test.mjs';
// Copy inputs and recompute posterior; imported snapshots are untrusted data.
export function revisionSnapshot(prior,scope,records){if(!Array.isArray(records)||records.length>64||records.some(r=>r?.scope!==scope))throw Error('scope');const p=structuredClone(prior),rs=structuredClone(records);return {version:1,scope,prior:p,records:rs,result:scopedRevision(p,rs,scope)}}
export function restoreRevision(s,scope){if(!s||s.version!==1||s.scope!==scope)throw Error('snapshot');return revisionSnapshot(s.prior,scope,s.records)}
const r={scope:'a',id:'x',verified:true,likelihood:[.9,.1]};
test('snapshot recomputes posterior instead of trusting stored result',()=>{const s=revisionSnapshot([.5,.5],'a',[r]);s.result.posterior=[0,1];assert(restoreRevision(s,'a').result.posterior[0]>.89)});
test('wrong scope rejected',()=>assert.throws(()=>restoreRevision(revisionSnapshot([.5,.5],'a',[r]),'b')));
test('foreign scope record rejected',()=>assert.throws(()=>revisionSnapshot([.5,.5],'a',[{...r,scope:'b'}])));
