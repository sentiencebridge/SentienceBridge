import test from 'node:test';
import assert from 'node:assert/strict';
import {auditHeldOutDataset} from './cognitive-heldout-integrity.mjs';
const cases=[{id:'case_a',claimSubject:'Alpha',claimObject:'Beta',memories:[{text:'Alpha supports beta.',source:'a'}]}];
const labels=[{id:'case_a',expected:'unassessed'}];
test('accepts structurally distinct paired cases and labels',()=>{
 const r=auditHeldOutDataset(cases,labels);
 assert.equal(r.passesBasicIntegrity,true);
 assert.equal(r.fingerprints.length,1);
});
test('detects answer leakage and duplicate input despite distinct ids',()=>{
 const r=auditHeldOutDataset([...cases,{...cases[0],id:'case_b',expected:'provisionally-supported'}],[...labels,{id:'case_b',expected:'unassessed'}]);
 assert.equal(r.passesBasicIntegrity,false);
 assert.ok(r.findings.some(f=>f.type==='duplicate-input'));
 assert.ok(r.findings.some(f=>f.type==='label-leakage'));
});
test('detects known training overlap and incomplete grading',()=>{
 const fp=auditHeldOutDataset(cases,labels).fingerprints;
 const r=auditHeldOutDataset(cases,[],{trainingFingerprints:fp});
 assert.ok(r.findings.some(f=>f.type==='known-training-overlap'));
 assert.ok(r.findings.some(f=>f.type==='missing-label'));
});
