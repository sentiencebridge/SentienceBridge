import {test} from 'node:test';import assert from 'node:assert/strict';import {scannerSession} from './scan-session-v136.test.mjs';
export function exportReview(session){const {report,digest}=session.close();return JSON.stringify({report,digest},null,2)}
const row=(serial,location='A')=>({product:'P',serial,location});
test('export freezes scan session and remains review only',()=>{const s=scannerSession('shift',[row('1')]);assert(s.scan(row('1','B')));const r=JSON.parse(exportReview(s));assert.equal(r.report.result.misplaced.length,1);assert.equal(r.report.adjustment_allowed,false);assert(!s.scan(row('2')));assert.match(r.digest,/^[a-f0-9]{64}$/)});
test('repeat export stable',()=>{const s=scannerSession('shift',[]);assert.equal(exportReview(s),exportReview(s))});
test('missing stock reported',()=>{const s=scannerSession('shift',[row('1')]);assert.equal(JSON.parse(exportReview(s)).report.result.missing.length,1)});
