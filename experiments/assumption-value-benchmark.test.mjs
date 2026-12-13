import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEnvironments} from './cognitive-assumption-environments.mjs';
import {chooseResolution,resolutionFeatures} from './cognitive-assumption-value.mjs';
import {makeResolutionEvaluation} from './assumption-value-evaluation.mjs';
import {evaluateResolution} from './assumption-value-benchmark.mjs';
test('decision relevance distinguishes essential and irrelevant identities',()=>{
 const episodes=makeResolutionEvaluation();
 for(const [i,expected] of [[0,'mem_first'],[12,'mem_second']]){
  const t=buildEnvironments(episodes[i].input);
  const prior=structuredClone(t);
  for(const mode of ['entropy','invariance'])assert.equal(chooseResolution(t,{},mode).id,expected);
  const f=resolutionFeatures(t);
  assert.ok(f.find(x=>x.id===expected).informationGain>0);
  assert.equal(f.find(x=>x.id!==expected).informationGain,0);
  assert.deepEqual(t,prior);
 }
 const t=buildEnvironments(episodes[24].input);
 assert.equal(chooseResolution(t).id,null);
});
test('matched budget, oracle bounds and no unsupported invariant commitments',()=>{
 const r=evaluateResolution(makeResolutionEvaluation().filter((_,i)=>i%12===0));
 assert.equal(r.evalRuns,90);
 for(const row of r.rows){
  assert.ok(row.request<=1);
  assert.equal(row.unsupported,false);
  assert.equal(row.falseCommitment,false);
  if(row.before!=='provenance-undetermined'&&['entropy','invariance','fixed-stop'].includes(row.mode))assert.equal(row.request,0);
  assert.ok(!row.correct||r.oracles.find(o=>o.episode===row.episode&&o.seed===row.seed).anyCorrect);
 }
});
