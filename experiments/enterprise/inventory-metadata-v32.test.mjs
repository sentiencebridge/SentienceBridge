// Test explicit coverage validation, no inventory writes.
import {test} from 'node:test';import assert from 'node:assert/strict';import {coverageReport} from './inventory-coverage-v31.mjs';
const h='product,serial,location\n',e=h+'P1,001,A\n',meta={first:{snapshot:'S',session:'1',counter:'A',covered:['A']},second:{snapshot:'S',session:'2',counter:'B',covered:['A']}};
test('empty count is distinct from uncovered location',()=>{const r=coverageReport(e,h,h,meta);assert.equal(r.rows[0].first,'not_found_in_counted_location');assert.equal(r.rows[0].adjustment_allowed,false);});
test('same observation outside both coverage sets withheld',()=>{const r=coverageReport(e,h+'P1,001,C\n',h+'P1,001,C\n',meta);assert.equal(r.status,'review_coverage_conflict');assert.equal(r.violations.length,2);assert.equal(r.rows.length,0);});
test('malformed metadata cannot produce an inventory report',()=>{assert.throws(()=>coverageReport(e,e,e,{...meta,second:{...meta.second,covered:null}}));});
test('different snapshots withheld even when counts agree',()=>{assert.equal(coverageReport(e,e,e,{...meta,second:{...meta.second,snapshot:'T'}}).status,'review_independence');});
