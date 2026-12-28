import test from 'node:test';
import assert from 'node:assert/strict';
import {inspectSourceProvenance} from './cognitive-source-provenance.mjs';
test('flags matching full text across sources without asserting common origin',()=>{
 const result=inspectSourceProvenance([
  {text:'Hypothesis supports proposal.',source:'a'},
  {text:' hypothesis   supports proposal. ',source:'b'}
 ]);
 assert.equal(result.possibleDuplicates.length,1);
 assert.equal(result.sharedOrigins.length,0);
});
test('reports explicit shared origins separately from content similarity',()=>{
 const result=inspectSourceProvenance([
  {text:'First independent excerpt.',source:'a',origin:'article_1'},
  {text:'Different excerpt.',source:'b',origin:'article_1'}
 ]);
 assert.equal(result.possibleDuplicates.length,0);
 assert.equal(result.sharedOrigins.length,1);
});
test('rejects malformed source and origin metadata',()=>{
 assert.throws(()=>inspectSourceProvenance([{text:'x',source:' '}]));
 assert.throws(()=>inspectSourceProvenance([{text:'x',source:'a',origin:''}]));
});
