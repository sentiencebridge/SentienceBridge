// Deterministic synthetic experiences through the real Hestia V3 runtime.
import {readFileSync} from 'node:fs';import {resolve} from 'node:path';import {pathToFileURL} from 'node:url';import assert from 'node:assert/strict';
const root=resolve(process.argv[2],'experiments/hestia');
const {createHestia}=await import(pathToFileURL(resolve(root,'runtime.mjs')));
const {temporalRecall}=await import(pathToFileURL(resolve(root,'experience-v3.mjs')));
const c=JSON.parse(readFileSync(resolve(root,'concepts.json'))),w=JSON.parse(readFileSync(resolve(root,'world.json')));
let state=707104;function rnd(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state}
const codes=[],expected=[];let evidence_count=0,future_excluded=0;
for(let i=0;i<64;i++){
 const h=createHestia(c,w);assert(h.act({type:'move',target:'lab'}).ok);const truth=[];
 for(let j=0;j<8;j++){const a=10+rnd()%80;let b=10+rnd()%80;if(a===b)b++;truth.push(Number(a>b));assert(h.act({type:'experiment',lightA:a,lightB:b}).ok)}
 const journal=h.exportJournal(),row=[];
 for(let j=0;j<8;j++){const asOf=j+2;const r=temporalRecall(c,w,journal,{room:'lab',actionType:'experiment',asOf,limit:1});assert.equal(r.matches.length,1);const m=r.matches[0];assert.equal(m.sequence,asOf);assert.equal(r.authority,false);assert.equal(r.ingestion,false);assert.match(m.eventId,/^hestia-v2:[a-f0-9]{64}$/);evidence_count++;future_excluded++;row.push(Number(m.observation.after[0]>m.observation.after[1]))}
 codes.push(row);expected.push(truth);
}
console.log(JSON.stringify({codes,expected,evidence_count,future_excluded}));
