import test from 'node:test';
import assert from 'node:assert/strict';
import {assessExternalVerification} from './cognitive-external-verification.mjs';
const memories=[{text:'Hypothesis supports proposal.',source:'synthetic:a'},{text:'Hypothesis contradicts proposal.',source:'synthetic:b'}];
test('records externally supplied verification without upgrading unverified evidence',()=>{
 const r=assessExternalVerification(memories,[{id:'check_a',memoryIndex:0,status:'verified',verifier:'synthetic:reviewer',method:'synthetic:independent_check'}]);
 assert.equal(r.checks.length,1);
 assert.equal(r.unverifiedCount,1);
});
test('retains conflicting independent checks for review',()=>{
 const r=assessExternalVerification(memories,[
  {id:'check_a',memoryIndex:0,status:'verified',verifier:'synthetic:reviewer_a',method:'synthetic:comparison'},
  {id:'check_b',memoryIndex:0,status:'refuted',verifier:'synthetic:reviewer_b',method:'synthetic:comparison'}
 ]);
 assert.equal(r.checks.length,2);
});
test('rejects untraceable checks, invalid labels and duplicates',()=>{
 assert.throws(()=>assessExternalVerification(memories,[{id:'check_a',memoryIndex:99,status:'verified',verifier:'x',method:'y'}]));
 assert.throws(()=>assessExternalVerification(memories,[{id:'check_a',memoryIndex:0,status:'trusted',verifier:'x',method:'y'}]));
 assert.throws(()=>assessExternalVerification(memories,[{id:'check_a',memoryIndex:0,status:'verified',verifier:'x',method:'y'},{id:'check_a',memoryIndex:1,status:'refuted',verifier:'x',method:'y'}]));
});
