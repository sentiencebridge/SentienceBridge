import test from 'node:test';
import assert from 'node:assert/strict';
import {examineQuestion} from './cognitive-reasoning-workspace.mjs';

const edge = (subject, predicate, object, index, modality='asserted') => ({
  subject, predicate, object, modality,
  evidence: {memoryIndex:index, quote:`${subject} ${predicate} ${object}.`, source:`https://example.org/${index}`}
});

test('supported direct claim retains evidence and cautions', () => {
  const result=examineQuestion([edge('memory','supports','learning',0)],'MEMORY','learning');
  assert.equal(result.status,'evidence-found');
  assert.equal(result.evidenceSummary.directClaims,1);
  assert.equal(result.paths[0].evidence[0].memoryIndex,0);
  assert.equal(result.readOnly,true);
});

test('unsupported concepts never become inferred claims', () => {
  const result=examineQuestion([edge('memory','supports','learning',0)],'memory','consciousness');
  assert.equal(result.status,'unsupported');
  assert.equal(result.paths.length,0);
});

test('two independent claims form a qualified path, not a proven conclusion', () => {
  const result=examineQuestion([edge('memory','supports','learning',0),edge('learning','supports','reasoning',1)],'memory','reasoning');
  assert.equal(result.evidenceSummary.qualifiedPaths,1);
  assert.equal(result.uncertainty.hasIndirectOrModalClaims,true);
});

test('conflicting evidence is flagged, not silently resolved', () => {
  const result=examineQuestion([edge('memory','supports','learning',0),edge('memory','contradicts','learning',1)],'memory','learning');
  assert.equal(result.uncertainty.hasContradictions,true);
});

test('invalid concepts rejected', () => {
  assert.throws(()=>examineQuestion([], '', 'learning'),RangeError);
});
