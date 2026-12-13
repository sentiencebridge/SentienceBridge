// Browser client for V88 gateway. Host pins release SHA-256; no public model downloads.
const names=['explicit.onnx','context.onnx','voice.onnx','explain.onnx','snapshot.json','direction.onnx','direction.json','uncertainty.onnx','uncertainty.json'];
const hex=/^[a-f0-9]{64}$/;
const sha=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
const decode=b=>JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(b));
import {withAnchorComparison} from './anchor_comparison_v107.mjs';
import {directionalDialogue} from './directional_dialogue_v106.mjs';
export async function openPrototype({endpoint,release,publishableKey,getToken,createDialogue,ort,fetcher=fetch,allowLoopback=false}){
 if(typeof publishableKey!=='string'||!publishableKey||!hex.test(release)||!(new URL(endpoint).protocol==='https:'||allowLoopback&&/^http:\/\/127\.0\.0\.1:\d+\//.test(endpoint)))throw Error('Unavailable');
 let closed=false,dialogue=null,manifest=null,snapshot=null,pinnedToken=null,busy=false;
 async function request(body){
  if(closed)throw Error('Unavailable');
  const token=await getToken();
  if(typeof token!=='string'||!token||pinnedToken!==null&&pinnedToken!==token)throw Error('Unavailable');pinnedToken=token;
  const r=await fetcher(endpoint,{method:'POST',headers:{apikey:publishableKey,Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify(body),cache:'no-store',redirect:'error',credentials:'omit'});
  if(!r.ok||closed)throw Error('Unavailable');
  return r;
 }
 const authorize=async()=>{try{return (await (await request({op:'authorize'})).json()).authorized===true&&!closed;}catch{return false;}};
 async function bytes(name){
  const r=await request({op:'asset',release,name});
  const reader=r.body?.getReader();if(!reader)throw Error('Unavailable');
  let size=0;const parts=[];
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>16*1024*1024)throw Error('Unavailable');parts.push(value);}}
  finally{await reader.cancel().catch(()=>{});}
  const out=new Uint8Array(size);let pos=0;for(const p of parts){out.set(p,pos);pos+=p.length;}
  const expected=name==='manifest.json'?release:manifest?.files?.[name];
  if(!hex.test(expected)||await sha(out)!==expected||closed)throw Error('Unavailable');
  return out;
 }
 async function close(){if(closed)return;closed=true;manifest=null;snapshot=null;if(dialogue)await dialogue.close();}
 try{
  if(!await authorize())throw Error('Unavailable');
  const raw=await bytes('manifest.json');manifest=decode(raw);
  if(!manifest||!manifest.files||Object.keys(manifest.files).length!==names.length||!names.every(n=>hex.test(manifest.files[n]))||!hex.test(manifest.snapshotDigest))throw Error('Unavailable');
  snapshot=decode(await bytes('snapshot.json'));
  if(snapshot?.digest!==manifest.snapshotDigest)throw Error('Unavailable');
  const inner=await createDialogue(ort,name=>name==='manifest.json'?Promise.resolve(raw.slice()):bytes(name),authorize);dialogue=inner;
  const u=decode(await bytes('uncertainty.json'));if(!Array.isArray(u.vocab)||new Set(u.vocab).size!==u.vocab.length)throw Error('Unavailable');
  const comparison=await ort.InferenceSession.create(await bytes('uncertainty.onnx'),{executionProviders:['wasm']});
  const combined=withAnchorComparison(inner,ort,comparison,u.vocab,authorize);dialogue=combined;
  const direction=decode(await bytes('direction.json'));if(!Array.isArray(direction.vocab))throw Error('Unavailable');
  const parser=await ort.InferenceSession.create(await bytes('direction.onnx'),{executionProviders:['wasm']});
  dialogue=directionalDialogue(combined,ort,parser,direction.vocab,authorize);
  if(!await authorize())throw Error('Unavailable');
  return {async ask(q){
   if(closed||busy)return {answer:null,authority:false};busy=true;
   try{if(!await authorize())throw Error('Unavailable');const out=await dialogue.ask(snapshot,manifest.snapshotDigest,q);
    if(!await authorize()){await close();return {answer:null,authority:false};}
    return out;
   }catch{await close();return {answer:null,authority:false};}finally{busy=false;}
  },close};
 }catch{await close();throw Error('Unavailable');}
}
