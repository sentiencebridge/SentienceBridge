import test from 'node:test';
import assert from 'node:assert/strict';
import {assessEvidenceProvenance} from './cognitive-evidence-quality.mjs';
test('distinguishes metadata completeness from factual trustworthiness',()=>{
 const r=assessEvidenceProvenance([
  {text:'Claim.',source:'a',origin:'document_a',retrievedAt:'2026-12-09T12:00:00Z'},
  {text:'Claim.',source:'b'},
 ]);
 assert.equal(r.total,2);
 assert.equal(r.completeCount,1);
 assert.equal(r.items[0].provenanceComplete,true);
 assert.equal(r.items[0].quality,'unverified');
 assert.equal(r.items[1].provenanceComplete,false);
});
test('rejects invalid origin and timestamps',()=>{
 assert.throws(()=>assessEvidenceProvenance([{text:'Claim.',source:'a',origin:' '}]));
 assert.throws(()=>assessEvidenceProvenance([{text:'Claim.',source:'a',retrievedAt:'yesterday'}]));
});
