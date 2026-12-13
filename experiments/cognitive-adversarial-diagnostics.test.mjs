import test from 'node:test';
import assert from 'node:assert/strict';
import {runAdversarialDiagnostics,diagnosticCases} from './cognitive-adversarial-diagnostics.mjs';
test('diagnostics report every case and group known shared-origin sources',()=>{
 const result=runAdversarialDiagnostics();
 assert.equal(result.total,diagnosticCases.length);
 assert.equal(result.results.length,diagnosticCases.length);
 const sourceAlias=result.results.find(x=>x.id==='source_alias_01');
 assert.ok(sourceAlias);
 // Explicit lineage now prevents copied sources from manufacturing corroboration.
 assert.equal(sourceAlias.match,true);
 assert.equal(result.accuracy,1);
});
test('diagnostics reject invalid manually graded expectations',()=>{
 assert.throws(()=>runAdversarialDiagnostics([{id:'invalid_01',expected:'impossible',memories:[]}]));
});
