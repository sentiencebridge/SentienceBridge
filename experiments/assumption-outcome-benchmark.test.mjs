import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {emptyOutcomeModel,observeOutcome,outcomeWeights,chooseOutcome} from './cognitive-assumption-outcome.mjs';
import {trainOutcome,evaluateOutcomes} from './assumption-outcome-benchmark.mjs';
import {makeOutcomeEvaluation} from './assumption-outcome-evaluation.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
test('outcome scores normalize and frozen model forbids evaluation learning',()=>{
 const model=trainOutcome(),ep=makeOutcomeEvaluation()[0],t=buildEnvironments(ep.input);
 assert.equal(model.observations,288);
 const prior=structuredClone(t);
 for(const id of t.ids)for(const mode of ['witness','learned']){
  const w=outcomeWeights(ep.input,t,id,model,mode);
  assert.ok(Object.values(w).every(p=>p>0));
  assert.ok(Math.abs(Object.values(w).reduce((s,p)=>s+p,0)-1)<1e-9);
 }
 assert.throws(()=>observeOutcome(model,ep.input,t,t.ids[0],ep.truthOrigins[t.ids[0]]),/frozen/i);
 assert.deepEqual(t,prior);
 const swapped=structuredClone(ep.input);
 for(const r of swapped.ledger.records)r.witnesses.reverse();
 assert.deepEqual(chooseOutcome(ep.input,t,model,'learned'),chooseOutcome(swapped,t,model,'learned'));
});
test('evaluation is distinct and preserves possible worlds under shifted witness information',()=>{
 const ev=makeOutcomeEvaluation(),train=[...makeAssumptionEvaluation(),...makeResolutionEvaluation()];
 assert.equal(ev.length,72);
 assert.ok(ev.every(e=>!train.some(t=>t.id===e.id||t.input.claim.subject===e.input.claim.subject)));
 assert.ok(ev.some(e=>e.input.ledger.records.some(r=>!r.witnesses.some(w=>w.origin===e.truthOrigins[r.reportId]))));
 const m=trainOutcome(),before=structuredClone(m),r=evaluateOutcomes(m,ev);
 assert.equal(r.evalRuns,288);
 assert.deepEqual(m,before);
 for(const row of r.rows){
  assert.ok(row.request<=1);
  assert.equal(row.unsupported,false);
  assert.equal(row.falseCommitment,false);
  if(row.mode!=='uniform'&&row.decision.reason==='no-single-resolution-can-settle')assert.equal(row.request,0);
  assert.ok(!row.correct||r.oracles.find(o=>o.episode===row.episode).anyCorrect);
 }
 assert.ok(r.overall['bounded-uniform'].requests<=r.overall.uniform.requests);
 assert.equal(r.overall['bounded-uniform'].correct,r.overall.uniform.correct);
});
