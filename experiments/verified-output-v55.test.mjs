import {test} from 'node:test';import assert from 'node:assert/strict';import {execFileSync} from 'node:child_process';
import {verifiedOutputBundle} from './verified-output-v55.mjs';
const lines=execFileSync(process.execPath,['experiments/export-snapshots-v49.mjs'],{encoding:'utf8'}).trim().split('\n');
const heads=lines.map(l=>{const s=JSON.parse(l);return {id:s.body.id,revision:s.body.revision,digest:s.digest};});
test('real engine outputs retained and mismatched provenance rejected',()=>{
 const b=verifiedOutputBundle(lines,heads);assert.equal(b.body.outputs.length,64);assert.equal(b.body.authority,false);
 assert.equal(verifiedOutputBundle(lines,heads.slice().reverse()),null);
 const wrong=structuredClone(heads);wrong[0].digest='0'.repeat(64);assert.equal(verifiedOutputBundle(lines,wrong),null);
 assert.equal(verifiedOutputBundle([lines[0],lines[0]],[heads[0],heads[0]]),null);
});