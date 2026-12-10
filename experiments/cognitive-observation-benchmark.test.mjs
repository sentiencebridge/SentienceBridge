import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {inspectObservationCase} from './cognitive-observation-format-bridge.mjs';

test('run 30 independent synthetic observation cases through the experimental evidence engine',()=>{
 const cases=readFileSync(new URL('./fixtures/cognitive-observation-challenges.jsonl',import.meta.url),'utf8').trim().split('\n').map(JSON.parse);
 assert.equal(cases.length,30);
 const results=cases.map(inspectObservationCase);
 assert.equal(new Set(results.map(r=>r.id)).size,30);
 assert.ok(results.every(r=>['contested','provisionally-supported','provisionally-rejected','insufficient-independent-evidence','unassessed'].includes(r.assessment)));
 console.log('COGNITIVE_OBSERVATION_ENGINE_RESULTS='+JSON.stringify(results.map(({id,assessment,activeSupportingIds,activeOpposingIds})=>({id,assessment,activeSupportingIds,activeOpposingIds}))));
});
