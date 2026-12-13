import {test} from 'node:test';import assert from 'node:assert/strict';import {execFileSync} from 'node:child_process';import {canonical} from './decision-snapshot-v49.mjs';import {verifiedWireBundle} from './verified-output-v56.mjs';
const raw=execFileSync(process.execPath,['experiments/export-snapshots-v49.mjs'],{encoding:'utf8'}).trim().split('\n');const rows=raw.map(JSON.parse);const heads=rows.map(s=>({id:s.body.id,revision:s.body.revision,digest:s.digest})),lines=rows.map(canonical);
test('canonical exported engine records pass; duplicate fields and mismatched retained heads fail',()=>{
 assert.equal(verifiedWireBundle(lines,heads).body.outputs.length,64);
 const a=lines.slice();a[0]=a[0].replace('{"body":','{"digest":"'+heads[0].digest+'","body":');assert.equal(verifiedWireBundle(a,heads),null);
 a[0]=' '+lines[0];assert.equal(verifiedWireBundle(a,heads),null);assert.equal(verifiedWireBundle(lines,heads.slice().reverse()),null);
});