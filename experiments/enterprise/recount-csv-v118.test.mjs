import {test} from 'node:test';import assert from 'node:assert/strict';import {reviewRows} from './recount-export-v117.test.mjs';
// CSV interchange only; spreadsheet software may infer numeric types on import.
// Prefix formula-like strings for safety; preserve identifiers in raw export.
export function reviewCSV(a,o,r,e){const rows=reviewRows(a,o,r,e),cols=['warehouse','location','status','product','serial','delta','adjustment_allowed'];const cell=v=>{let s=v===null?'':String(v);if(typeof v==='string'&&/^[\s]*[=+\-@]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};return [cols.join(','),...rows.map(row=>cols.map(k=>cell(row[k])).join(','))].join('\r\n')}
const a=[{warehouse:'W',location:'L',counter:'b'}],r={warehouse:'W',location:'L',counter:'a',product:'0001',serial:'01'};
test('raw export retains identifier zeros',()=>assert.match(reviewCSV(a,[r],[],[{warehouse:'W',location:'L',counter:'b',pass:'recount'}]),/"0001","01","-1","false"/));
test('pending export leaves delta empty',()=>assert.match(reviewCSV(a,[r],[],[]),/"pending","","","","false"/));
test('source row validation blocks injected identifier',()=>assert.throws(()=>reviewCSV(a,[{...r,product:'=1+1'}],[],[])));
