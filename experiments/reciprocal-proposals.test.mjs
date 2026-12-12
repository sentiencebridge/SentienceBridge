import test from 'node:test';
import assert from 'node:assert/strict';
import {cases,publicRows,parseProposal,evaluateReciprocal} from './reciprocal-proposals.mjs';
test('proposal input omits symbolic recommendations and private truth; malformed output cannot authorize a query',()=>{
 const cs=cases(),p=publicRows(cs);
 assert.equal(p.length,cs.length);
 for(const r of p){
  assert.deepEqual(Object.keys(r.context).sort(),['claim','evidence']);
  assert.ok(r.context.evidence.every(e=>Object.keys(e).sort().join(',')==='declaredOrigin,excerpt,id'));
 }
 const c=cs.find(x=>x.packet.unresolvedIds.includes('mem_first'));
 assert.deepEqual(parseProposal('Check the first report.',c.packet),{valid:true,id:'mem_first'});
 assert.equal(parseProposal('Check the first report. It is verified.',c.packet).valid,false);
 assert.equal(parseProposal('Check the base report.',c.packet).valid,false);
 assert.equal(parseProposal('No check selected.',c.packet).valid,true);
});
test('calibration and held-out evaluation preserve evidence and reject unsupported proposals',()=>{
 const cs=cases(),before=structuredClone(cs);
 const proposed=Object.fromEntries(cs.map(c=>[c.id,'Check the first report.']));
 const r=evaluateReciprocal(cs,proposed);
 assert.equal(r.overall.symbolic.total,r.test);
 assert.equal(r.overall.gated.unsupported,0);
 assert.equal(r.overall.neural.unsupported,0);
 assert.deepEqual(cs,before);
});
