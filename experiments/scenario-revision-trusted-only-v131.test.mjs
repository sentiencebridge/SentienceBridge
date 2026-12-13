import {test} from 'node:test';import assert from 'node:assert/strict';import {revisionSnapshot} from './scenario-revision-snapshot-v129.test.mjs';
// Untrusted restored evidence must not influence the posterior at all.
export function restoreTrustedOnly(s,scope,verifyRecord){if(!s||s.version!==1||s.scope!==scope||!Array.isArray(s.records)||s.records.length>64||typeof verifyRecord!=='function'||s.records.some(r=>r?.scope!==scope))throw Error('snapshot');const records=[];for(const r of s.records){try{if(verifyRecord(structuredClone(r))===true)records.push({...structuredClone(r),verified:true})}catch{}}return revisionSnapshot(s.prior,scope,records)}
const a={scope:'lab',id:'a',verified:true,likelihood:[.9,.1]},b={scope:'lab',id:'b',verified:true,likelihood:[.01,.99]};
test('unverified snapshot claims excluded rather than downweighted',()=>assert(restoreTrustedOnly(revisionSnapshot([.5,.5],'lab',[a,b]),'lab',r=>r.id==='a').result.posterior[0]>.89));
test('verifier failure excludes claim',()=>assert.deepEqual(restoreTrustedOnly(revisionSnapshot([.5,.5],'lab',[a]),'lab',()=>{throw Error()}).result.posterior,[.5,.5]));
test('foreign scope fails closed',()=>assert.throws(()=>restoreTrustedOnly(revisionSnapshot([.5,.5],'lab',[a]),'other',()=>true)));
