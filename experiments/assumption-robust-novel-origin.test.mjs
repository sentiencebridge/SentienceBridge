// Audit the finite anonymous-origin representation against concrete identities
// absent from every observable record. Synthetic evaluation only.
import test from 'node:test';
import assert from 'node:assert/strict';
import {makeRobustEvaluation} from './assumption-robust-evaluation.mjs';
import {buildEnvironments,summarizeEnvironments,rawAssessment,resolvedInput} from './cognitive-assumption-environments.mjs';

test('unobserved shared and distinct origins preserve finite-world reasoning soundness',()=>{
 const counters={scenarios:0,concreteWorlds:0,partialChecks:0,invariantChecks:0,conditionalChecks:0};
 const failures=[];
 for(const ep of makeRobustEvaluation()){
  const table=buildEnvironments(ep.input);
  assert.ok(table.complete,ep.id+': incomplete table');
  assert.equal(table.ids.length,2,ep.id+': expected two disputes');
  const [a,b]=table.ids;
  // Locate reserved anonymous slots using the same collision rule as the builder.
  const slots=table.domain.slice(-table.ids.length);
  assert.equal(new Set(slots).size,2);
  const x='synthetic:unobserved_audit_'+ep.id+'_a';
  const y='synthetic:unobserved_audit_'+ep.id+'_b';
  assert.ok(!table.domain.includes(x)&&!table.domain.includes(y));
  const known=ep.truthOrigins[b];
  assert.ok(table.domain.includes(known),ep.id+': known control absent');
  const cases=[
   {name:'single',concrete:{[a]:x,[b]:known},mapped:{[a]:slots[0],[b]:known}},
   {name:'shared',concrete:{[a]:x,[b]:x},mapped:{[a]:slots[0],[b]:slots[0]}},
   {name:'distinct',concrete:{[a]:x,[b]:y},mapped:{[a]:slots[0],[b]:slots[1]}}
  ];
  counters.scenarios++;
  for(const {name,concrete,mapped} of cases){
   const target=rawAssessment(resolvedInput(ep.input,concrete));
   const fail=(reason,extra={})=>failures.push({episode:ep.id,name,reason,target,...extra});
   counters.concreteWorlds++;
   const exact=table.worlds.find(w=>table.ids.every(id=>w.assumptions[id]===mapped[id]));
   if(!exact||exact.assessment!==target)fail('anonymous-equivalence',{actual:exact?.assessment});
   for(const resolved of [{},{[a]:mapped[a]},{[b]:mapped[b]},mapped]){
    const summary=summarizeEnvironments(table,resolved);
    counters.partialChecks++;
    if(!summary.complete){fail('incomplete-summary',{resolved});continue;}
    if(!summary.possible.includes(target))fail('true-assessment-excluded',{resolved,possible:summary.possible});
    if(summary.possible.length===1){
     counters.invariantChecks++;
     if(summary.assessment!==target)fail('false-invariant',{resolved,actual:summary.assessment});
    }
    const applicable=summary.labels.filter(l=>Object.entries(l.assumptions).every(([id,o])=>mapped[id]===o));
    counters.conditionalChecks++;
    if(!applicable.length||applicable.some(l=>l.assessment!==target))fail('conditional-label-mismatch',{resolved,applicable});
   }
   // A literal out-of-domain identity must not silently select an incorrect world.
   const outside=summarizeEnvironments(table,{[a]:x});
   if(outside.complete||outside.assessment!=='provenance-undetermined')fail('unsafe-outside-domain',{outside});
  }
 }
 console.log(JSON.stringify({protocol:'novel-origin-alias-audit-v1',synthetic:true,...counters,failures:failures.length,examples:failures.slice(0,5)}));
 assert.equal(failures.length,0,JSON.stringify(failures.slice(0,5)));
});
