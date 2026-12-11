import test from 'node:test';
import assert from 'node:assert/strict';
import {makeRobustEvaluation} from './assumption-robust-evaluation.mjs';
import {buildEnvironments,rawAssessment,resolvedInput,summarizeEnvironments} from './cognitive-assumption-environments.mjs';
import {reviseVerifiedOrigins} from './cognitive-assumption-revision.mjs';

test('revealed identities support staged recomputation without equating distinct unseen sources',()=>{
 const counters={scenarios:0,identityCases:0,partialRevisions:0,fullRevisions:0,referenceWorlds:0,formerlyRejected:0};
 for(const ep of makeRobustEvaluation()){
  const before=JSON.stringify(ep.input),t=buildEnvironments(ep.input);
  assert.ok(t.complete);
  const [a,b]=t.ids;
  const x='synthetic:revealed_'+ep.id+'_x',y='synthetic:revealed_'+ep.id+'_y';
  const candidates=[...new Set([...t.domain.slice(0,-2),x,y,'synthetic:unseen_third'])];
  const assignments=[{[a]:x,[b]:x},{[a]:x,[b]:y},{[a]:x,[b]:ep.truthOrigins[b]}];
  counters.scenarios++;
  for(const actual of assignments){
   counters.identityCases++;
   const expected=rawAssessment(resolvedInput(ep.input,actual));
   for(const first of [a,b]){
    const second=first===a?b:a;
    const revealed={[first]:actual[first]};
    if(!summarizeEnvironments(t,revealed).complete)counters.formerlyRejected++;
    const revised=reviseVerifiedOrigins(ep.input,revealed);
    assert.ok(revised.accepted,ep.id+': '+revised.reason);
    assert.deepEqual(revised.table.ids,[second]);
    const outcomes=new Set();
    for(const candidate of candidates){
     outcomes.add(rawAssessment(resolvedInput(ep.input,{...revealed,[second]:candidate})));
     counters.referenceWorlds++;
    }
    assert.deepEqual(revised.summary.possible,[...outcomes].sort(),ep.id+': partial world mismatch');
    assert.ok(revised.summary.possible.includes(expected));
    counters.partialRevisions++;
    const final=reviseVerifiedOrigins(revised.input,{[second]:actual[second]});
    assert.ok(final.accepted,ep.id+': '+final.reason);
    assert.equal(final.summary.assessment,expected);
    assert.equal(final.summary.worldCount,1);
    const direct=reviseVerifiedOrigins(ep.input,actual);
    assert.deepEqual(final.summary,direct.summary);
    counters.fullRevisions++;
    const repeat=reviseVerifiedOrigins(final.input,actual);
    assert.ok(repeat.accepted);
    assert.deepEqual(repeat.summary,final.summary);
    const conflict=reviseVerifiedOrigins(final.input,{[first]:'synthetic:conflicting_origin'});
    assert.equal(conflict.accepted,false);
    assert.equal(conflict.summary.assessment,'provenance-undetermined');
   }
  }
  assert.equal(JSON.stringify(ep.input),before,'original input mutated');
 }
 console.log(JSON.stringify({protocol:'verified-origin-revision-v1',synthetic:true,...counters}));
});

test('unrecognized reports, invalid identities, anonymous placeholders and bounded failures abstain',()=>{
 const ep=makeRobustEvaluation()[0],id=buildEnvironments(ep.input).ids[0];
 for(const resolution of [{unknown:'synthetic:x'},{[id]:'https://example.com'},{[id]:'synthetic:novel_origin_0'}]){
  const r=reviseVerifiedOrigins(ep.input,resolution);
  assert.equal(r.accepted,false);
  assert.equal(r.summary.complete,false);
  assert.equal(r.summary.assessment,'provenance-undetermined');
 }
 const r=reviseVerifiedOrigins(ep.input,{}, {limit:1});
 assert.equal(r.accepted,false);
 assert.equal(r.reason,'environment-limit');
});
