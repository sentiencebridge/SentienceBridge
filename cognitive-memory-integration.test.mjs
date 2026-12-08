import assert from 'node:assert/strict';
import {mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const dir=await mkdtemp(join(tmpdir(),'cognitive-recall-test-'));
try{
 const statePath=join(dir,'state.json');
 const before={id:'fixture',cycle:8,graph:{},neural:{},language:{},searched:['Aesthetics'],frontier:['Aesthetics','Curiosity'],memory:[{text:'Curiosity: Curiosity is the desire to learn.',source:'https://example.org/curiosity',time:'2026-01-01'}]};
 await writeFile(statePath,JSON.stringify(before));
 // Inject a deterministic fake Wikipedia response in a child process. No network or database writes.
 const preload=join(dir,'mock-fetch.mjs');
 await writeFile(preload,"globalThis.fetch=async()=>({ok:true,json:async()=>({query:{pages:{'99':{title:'Curiosity',extract:'Learning through exploration.',pageid:99}}}}})});");
 const worker=fileURLToPath(new URL('./cognitive-worker.mjs',import.meta.url));
 const run=spawnSync(process.execPath,['--import',preload,worker],{env:{...process.env,COGNITIVE_STATE_PATH:statePath},encoding:'utf8'});
 assert.equal(run.status,0,run.stderr);
 const after=JSON.parse(await readFile(statePath,'utf8'));
 assert.equal(after.cycle,9);
 assert.equal(after.memory.length,2);
 assert.deepEqual(after.memory[0],before.memory[0]);
 assert.equal(after.lastRecall.topic,'Curiosity');
 assert.equal(after.lastRecall.status,'matching_memories_found');
 assert.equal(after.lastRecall.evidence[0].source,'https://example.org/curiosity');
 assert.equal(after.searched.at(-1),'Curiosity');
 console.log('Offline worker integration passed: memory recalled, original record preserved, new learning saved.');
}finally{await rm(dir,{recursive:true,force:true})}
