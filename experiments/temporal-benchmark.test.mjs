import test from 'node:test';
import assert from 'node:assert/strict';
import {appendEvidenceEvents,selectCurrentEvidence} from './cognitive-temporal-evidence.mjs';
import {makeTemporalEpisodes} from './temporal-benchmark-fixtures.mjs';
import {runTemporalBenchmark} from './temporal-benchmark.mjs';
const m=(id,source='a',text='Alpha supports proposal.')=>({id,source:'synthetic:'+source,text});
const e=(id,fields)=>({id,reviewer:'synthetic:reviewer',...fields});
test('expiry boundary and no deletion of old memory',()=>{
 const memory=[m('mem_a')],ledger=appendEvidenceEvents([],memory,[e('event_a',{kind:'expiry',memoryId:'mem_a',validUntil:3})],1);
 assert.equal(selectCurrentEvidence(memory,ledger,2).active.length,1);
 assert.equal(selectCurrentEvidence(memory,ledger,3).excluded[0].reasons[0],'expired');
 assert.equal(memory.length,1);
});
test('explicit same-origin correction only; future corrections rejected',()=>{
 const memory=[m('mem_a'),m('mem_b','a','Alpha contradicts proposal.'),m('mem_c','b')];
 const event=e('event_a',{kind:'supersession',oldId:'mem_a',newId:'mem_b'});
 assert.throws(()=>appendEvidenceEvents([],memory.slice(0,1),[event],1));
 assert.throws(()=>appendEvidenceEvents([],memory,[{...event,newId:'mem_c'}],1));
 const ledger=appendEvidenceEvents([],memory,[event],2);
 assert.equal(selectCurrentEvidence(memory,ledger,1).active.length,3);
 assert.deepEqual(selectCurrentEvidence(memory,ledger,2).active.map(x=>x.id),['mem_b','mem_c']);
});
test('audits are deduplicated, require three cases and group by origin',()=>{
 const memory=[{...m('mem_a','mirror'),origin:'synthetic:a'},m('mem_b','b')];
 const audits=[0,1,2].map(i=>e('event_'+i,{kind:'audit',origin:'synthetic:a',caseId:'case_'+i,correct:false}));
 const partial=appendEvidenceEvents([],memory,audits.slice(0,2),1);
 assert.equal(selectCurrentEvidence(memory,partial,1).active.length,2);
 const full=appendEvidenceEvents(partial,memory,audits.slice(2),2);
 assert.equal(selectCurrentEvidence(memory,full,2).excluded[0].id,'mem_a');
 assert.throws(()=>appendEvidenceEvents(full,memory,[{...audits[0],id:'event_x'}],3));
});
test('all arms preserve V1 baseline and missing metadata does not magically improve',()=>{
 const eps=makeTemporalEpisodes(),before=JSON.stringify(eps);
 const r=runTemporalBenchmark(eps);
 assert.equal(r.cycles,480);assert.equal(r.overall.unchanged.correct,310);
 assert.ok(r.overall.combined.correct>310);
 assert.equal(r.byAvailability.missing.combined.correct,r.byAvailability.missing.unchanged.correct);
 assert.equal(r.byFamily['condition-shift'].reliability.correct,r.byFamily['condition-shift'].unchanged.correct);
 assert.equal(r.byFamily['false-consensus'].temporal.correct,r.byFamily['false-consensus'].unchanged.correct);
 assert.equal(JSON.stringify(eps),before);
});
