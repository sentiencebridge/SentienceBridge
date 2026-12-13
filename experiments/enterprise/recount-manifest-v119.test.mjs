import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {reviewCSV} from './recount-csv-v118.test.mjs';
export function reviewManifest(a,o,r,e){const csv=reviewCSV(a,o,r,e);return {csv,sha256:createHash('sha256').update(csv,'utf8').digest('hex'),adjustment_allowed:false}}
export function verifyManifest(m){return !!m&&typeof m.csv==='string'&&m.csv.length<=8e6&&m.adjustment_allowed===false&&createHash('sha256').update(m.csv,'utf8').digest('hex')===m.sha256}
const a=[{warehouse:'W',location:'L',counter:'b'}],r={warehouse:'W',location:'L',counter:'a',product:'0001',serial:'01'};
test('export digest verifies',()=>assert(verifyManifest(reviewManifest(a,[r],[],[]))));
test('edited export fails verification',()=>{const m=reviewManifest(a,[r],[],[]);assert(!verifyManifest({...m,csv:m.csv+'x'}))});
test('manifest does not grant adjustment authority',()=>assert(!verifyManifest({...reviewManifest(a,[r],[],[]),adjustment_allowed:true})));
