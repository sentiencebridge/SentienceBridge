import {test} from 'node:test';import assert from 'node:assert/strict';import {createHash} from 'node:crypto';import {replayReview} from './scan-conflict-review-v147.test.mjs';
export function scanDigest(rows){if(!Array.isArray(rows)||rows.length>16000)throw Error('rows');const data=rows.map(r=>['product','serial','location'].map(k=>{if(typeof r?.[k]!=='string'||r[k].length>256)throw Error('field');return r[k]}));return createHash('sha256').update(JSON.stringify(data)).digest('hex')}
export function boundReplay(rows,commands,expectedDigest){if(scanDigest(rows)!==expectedDigest)throw Error('source changed');return replayReview(rows,commands)}
const rows=[{product:'P',serial:'001',location:'A'},{product:'P',serial:'001',location:'B'}],cmd=[{index:1,revision:0,expected:rows[1]}];
test('bound replay reconstructs reviewed inventory',()=>assert.deepEqual(boundReplay(rows,cmd,scanDigest(rows)).rows,[rows[0]]));
test('changed or reordered scans reject stale review',()=>{let digest=scanDigest(rows);assert.throws(()=>boundReplay([...rows].reverse(),cmd,digest));assert.throws(()=>boundReplay([{...rows[0],serial:'1'},rows[1]],cmd,digest))});
