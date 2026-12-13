import {test} from 'node:test';import assert from 'node:assert/strict';import {restoreRevision,revisionSnapshot} from './scenario-revision-snapshot-v129.test.mjs';
// Serialized verification flags are not evidence of verification. Host callback must confirm each claim.
export function verifiedRestore(s,scope,verifyRecord){if(typeof verifyRecord!=='function')throw Error('verifier');const clean=restoreRevision(s,scope);const records=clean.records.map(r=>({...r,verified:r.verified===true&&verifyRecord(structuredClone(r))===true}));return revisionSnapshot(clean.prior,scope,records)}
const a={scope:'lab',id:'x',verified:true,likelihood:[.9,.1]},b={...a,likelihood:[.1,.9]};
test('untrusted claimed verification does not override trusted correction',()=>{const s=revisionSnapshot([.5,.5],'lab',[a,b]);const r=verifiedRestore(s,'lab',x=>x.likelihood[1]===.9);assert(r.result.posterior[1]>.89)});
test('no verifier fails closed',()=>assert.throws(()=>verifiedRestore(revisionSnapshot([.5,.5],'lab',[a]),'lab')));
test('verified contradictory evidence remains conflict',()=>assert.equal(verifiedRestore(revisionSnapshot([.5,.5],'lab',[a,b]),'lab',()=>true).result.status,'conflict'));
