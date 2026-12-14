import {test} from 'node:test';import assert from 'node:assert/strict';import {scannerSession} from './scan-session-v136.test.mjs';
export function scanLine(session,line){if(typeof line!=='string'||line.length>384)return false;const fields=line.trim().split('|');if(fields.length!==3||fields.some(x=>!x.trim()))return false;return session.scan({product:fields[0].trim(),serial:fields[1].trim(),location:fields[2].trim()})}
test('scanner text enters review session',()=>{const s=scannerSession('shift',[]);assert(scanLine(s,'P|1|A'));assert.equal(s.report().report.result.unexpected.length,1)});
test('malformed input does not mutate',()=>{const s=scannerSession('shift',[]);assert(!scanLine(s,'P|1'));assert(!scanLine(s,'P||A'));assert.equal(s.report().report.result.unexpected.length,0)});
test('closed session rejects scan',()=>{const s=scannerSession('shift',[]);s.close();assert(!scanLine(s,'P|1|A'))});
