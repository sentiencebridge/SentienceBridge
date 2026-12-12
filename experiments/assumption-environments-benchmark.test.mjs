import test from 'node:test';
import assert from 'node:assert/strict';
import {buildEnvironments,summarizeEnvironments,resolvedInput,rawAssessment} from './cognitive-assumption-environments.mjs';
import {makeAssumptionEvaluation} from './assumption-environments-evaluation.mjs';
import {evaluateEnvironments} from './assumption-environments-benchmark.mjs';
test('two-dispute environments include shared and distinct novel source patterns without mutating evidence',()=>{
 const ep=makeAssumptionEvaluation()[0],before=structuredClone(ep.input),t=buildEnvironments(ep.input);
 assert.equal(t.complete,true);assert.equal(t.ids.length,2);
 const novel=t.domain.filter(x=>x.startsWith('synthetic:novel_origin_'));
 assert.equal(novel.length,2);
 assert.ok(t.worlds.some(w=>t.ids.every(id=>w.assumptions[id]===novel[0])));
 assert.ok(t.worlds.some(w=>t.ids.every((id,i)=>w.assumptions[id]===novel[i])));
 assert.deepEqual(ep.input,before);
 assert.equal(summarizeEnvironments(buildEnvironments(ep.input,{limit:1})).assessment,'provenance-undetermined');
 assert.equal(summarizeEnvironments(t,{unknown:'synthetic:a'}).complete,false);
});
test('conditional labels are sound and exhaustive in the modeled environments and revise consistently',()=>{
 const episodes=makeAssumptionEvaluation().filter((_,i)=>i%12===0);
 const r=evaluateEnvironments(episodes);
 assert.equal(r.stageEvaluations,36);
 for(const row of r.rows){
  assert.ok(row.labelsSound&&row.labelsCover&&row.actualWorldCovered&&row.freshAgreement);
  if(row.stage===2){assert.equal(row.cached.worldCount,1);assert.equal(row.cached.assessment,row.target);}
 }
 assert.ok(r.rows.some(r=>r.stage===0&&r.cached.reason==='assumption-dependent'));
 assert.ok(r.rows.some(r=>r.stage===0&&r.cached.reason==='invariant'));
});
test('external resolution filtering is order-independent and does not mutate the original table',()=>{
 const ep=makeAssumptionEvaluation()[12],t=buildEnvironments(ep.input),before=structuredClone(t);
 const a=Object.fromEntries(Object.entries(ep.truthOrigins)),b=Object.fromEntries(Object.entries(a).reverse());
 assert.deepEqual(summarizeEnvironments(t,a),summarizeEnvironments(t,b));
 assert.equal(summarizeEnvironments(t,a).assessment,rawAssessment(resolvedInput(ep.input,a)));
 assert.deepEqual(t,before);
});
