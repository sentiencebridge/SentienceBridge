import {test} from 'node:test';import assert from 'node:assert/strict';import {execFileSync} from 'node:child_process';import {canonical} from './decision-snapshot-v49.mjs';import {verifiedWireBundle} from './verified-output-v56.mjs';import {verifyRetainedBundle} from './verified-output-v57.mjs';
test('retained bundle validates complete ordered engine output, rejects wrong independent digest',()=>{
 const rows=execFileSync(process.execPath,['experiments/export-snapshots-v49.mjs'],{encoding:'utf8'}).trim().split('\n').map(JSON.parse),heads=rows.map(s=>({id:s.body.id,revision:s.body.revision,digest:s.digest}));
 const b=verifiedWireBundle(rows.map(canonical),heads),raw=canonical(b);assert.ok(verifyRetainedBundle(raw,heads,b.digest));
 assert.equal(verifyRetainedBundle(raw,heads,'0'.repeat(64)),null);assert.equal(verifyRetainedBundle(raw,heads.slice().reverse(),b.digest),null);
 const bad=structuredClone(b);bad.body.outputs.pop();assert.equal(verifyRetainedBundle(canonical(bad),heads,b.digest),null);
});