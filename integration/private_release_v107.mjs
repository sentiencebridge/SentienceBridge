// Build a hash-pinned release from private local model files and a verified cognitive decision.
// No upload, network, or hosted project access. Caller must independently retain expected digest.
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
const names=['explicit.onnx','context.onnx','voice.onnx','explain.onnx','direction.onnx','direction.json','uncertainty.onnx','uncertainty.json'];
const hash=b=>createHash('sha256').update(b).digest('hex');
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
export async function packRelease({modelDir,snapshot,retained,outDir}){
 if(!snapshot||!snapshot.body||snapshot.body.kind!=='decision'||snapshot.body.data?.record?.authority!==false||typeof retained!=='string'||!/^[a-f0-9]{64}$/.test(retained)||snapshot.digest!==retained||hash(canonical(snapshot.body))!==retained)throw Error('Unverified snapshot');
 const manifest=JSON.parse(await readFile(join(modelDir,'manifest.json'),'utf8'));
 if(manifest.context_features!=='v104'||!['explicit','context','voice','explain'].every(k=>Array.isArray(manifest[k])&&manifest[k].length>0))throw Error('Unsupported model manifest');
 const files={},bytes={};
 for(const n of names){const b=await readFile(join(modelDir,n));if(!b.length||b.length>16*1024*1024)throw Error('Asset bound');bytes[n]=b;files[n]=hash(b);}
 bytes['snapshot.json']=Buffer.from(canonical(snapshot));files['snapshot.json']=hash(bytes['snapshot.json']);
 const meta=Buffer.from(JSON.stringify({...manifest,files,snapshotDigest:retained}));
 const release=hash(meta),dest=join(outDir,release);await mkdir(dest,{recursive:false,mode:0o700});
 for(const [n,b] of Object.entries(bytes))await writeFile(join(dest,n),b,{flag:'wx',mode:0o600});
 await writeFile(join(dest,'manifest.json'),meta,{flag:'wx',mode:0o600});
 return {release,snapshotDigest:retained,assets:Object.keys(files).length,authority:false};
}
