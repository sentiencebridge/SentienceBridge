import {test} from 'node:test';import assert from 'node:assert/strict';import {mkdtemp,mkdir,readFile,writeFile,rm} from 'node:fs/promises';import {tmpdir} from 'node:os';import {join} from 'node:path';import {createHash} from 'node:crypto';import {packRelease} from './private_release_v104.mjs';
const hash=b=>createHash('sha256').update(b).digest('hex');
test('actual exported decision and actual ONNX files are pinned; wrong retained digest rejected',async()=>{
 const root=await mkdtemp(join(tmpdir(),'release-v93-'));try{
 const snapshot=JSON.parse((await readFile(process.env.SNAPSHOT_FILE,'utf8')).split('\n')[0]);const outDir=join(root,'out');await mkdir(outDir);
 const p={modelDir:process.env.MODEL_DIR,snapshot,retained:snapshot.digest,outDir};
 await assert.rejects(packRelease({...p,retained:'0'.repeat(64)}));const r=await packRelease(p);
 const path=join(outDir,r.release),raw=await readFile(join(path,'manifest.json')),manifest=JSON.parse(raw);
 assert.equal(hash(raw),r.release);assert.equal(manifest.snapshotDigest,snapshot.digest);
 for(const [n,h] of Object.entries(manifest.files))assert.equal(hash(await readFile(join(path,n))),h);
 assert.equal(r.assets,7);await assert.rejects(packRelease(p));
 }finally{await rm(root,{recursive:true,force:true});}
});