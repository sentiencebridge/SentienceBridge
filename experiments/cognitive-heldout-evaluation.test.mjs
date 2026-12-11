import test from 'node:test';
import assert from 'node:assert/strict';
import {predictHeldOutCases,gradeHeldOutPredictions} from './cognitive-heldout-evaluation.mjs';
const cases=[
 {id:'case_a',claimSubject:'Hypothesis',claimObject:'Proposal',memories:[{text:'Hypothesis supports proposal.',source:'a'},{text:'Hypothesis supports proposal.',source:'b'}]},
 {id:'case_b',claimSubject:'Hypothesis',claimObject:'Proposal',memories:[{text:'Hypothesis may support proposal.',source:'a'}]}
];
test('predict first, grade separately without labels in prediction inputs',()=>{
 const predictions=predictHeldOutCases(cases);
 assert.equal(predictions[0].candidate,'provisionally-supported');
 assert.equal(predictions[1].candidate,'unassessed');
 assert.ok(predictions.every(p=>!('expected' in p)));
 const report=gradeHeldOutPredictions(predictions,[{id:'case_a',expected:'provisionally-supported'},{id:'case_b',expected:'unassessed'}]);
 assert.equal(report.candidate.total,2);
});
test('rejects missing labels and duplicate case IDs',()=>{
 const predictions=predictHeldOutCases(cases);
 assert.throws(()=>gradeHeldOutPredictions(predictions,[{id:'case_a',expected:'provisionally-supported'}]));
 assert.throws(()=>predictHeldOutCases([cases[0],cases[0]]));
 assert.throws(()=>gradeHeldOutPredictions(predictions,[{id:'case_a',expected:'unassessed'},{id:'case_a',expected:'unassessed'}]));
});

test('refuses leaked answer keys during prediction',()=>{
 for(const key of ['expected','label','answer','groundTruth']){
  assert.throws(()=>predictHeldOutCases([{...cases[0],[key]:'unassessed'}]),/answer key/);
 }
});
