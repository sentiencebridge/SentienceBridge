import test from 'node:test';
import assert from 'node:assert/strict';
import {makeLearningPacket,languageExamples} from './cognitive-language-interface.mjs';
import {buildLanguageCorpus} from './cognitive-language-corpus.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {trainRobust} from './assumption-robust-benchmark.mjs';
import {resolvedInput} from './cognitive-assumption-environments.mjs';
test('packet exposes observed evidence and uncertainty, not hidden identity truth',()=>{
 const models=trainRobust(),ep=makeAssumptionEvaluation()[12],before=structuredClone(ep.input);
 const p=makeLearningPacket(ep.input,models);
 assert.deepEqual(ep.input,before);
 assert.equal(p.synthetic,true);
 assert.equal(p.unresolvedIds.length,2);
 assert.equal(p.assessment,'provenance-undetermined');
 assert.ok(p.evidence.filter(e=>p.unresolvedIds.includes(e.id)).every(e=>e.verifiedOrigin===null));
 assert.ok(!Object.hasOwn(p,'truthOrigins')&&!Object.hasOwn(p,'truth'));
 const id=p.unresolvedIds[0],next=makeLearningPacket(resolvedInput(ep.input,{[id]:ep.truthOrigins[id]}),models);
 assert.equal(next.evidence.find(e=>e.id===id).verifiedOrigin,ep.truthOrigins[id]);
 assert.equal(next.unresolvedIds.length,1);
 assert.ok(languageExamples(p,'train','probe').every(e=>e.context===p));
});
test('corpus is split by scenarios and faithfully preserves bounded assessments',()=>{
 const r=buildLanguageCorpus();
 const seen=new Map();
 for(const row of r.rows){
  const subject=row.context.claim.subject;
  if(seen.has(subject))assert.equal(seen.get(subject),row.split);
  seen.set(subject,row.split);
  assert.ok(row.answer.length>0&&row.question.length>0);
  if(row.intent==='evidence')assert.ok(row.answer.includes(row.context.evidence[0].excerpt));
  if(row.intent==='assessment'&&row.context.assessment==='provenance-undetermined')assert.ok(row.answer.includes('undetermined'));
 }
 assert.equal(new Set(r.rows.map(x=>x.id)).size,r.rows.length);
 for(const d of r.diagnostics)assert.ok(d.faithful&&d.exactEvidence&&d.noPrematureVerification&&d.allAnswersReproducible);
 assert.equal(r.summary.train.episodes,144);
 assert.equal(r.summary.validation.episodes,72);
 assert.equal(r.summary.test.episodes,72);
});
