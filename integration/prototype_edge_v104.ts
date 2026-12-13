// Staged Edge Function adapter; deploy only into an isolated Supabase project.
import {prototypeGateway} from './prototype_gateway_v104.mjs';
const base=Deno.env.get('SUPABASE_URL'),key=Deno.env.get('SUPABASE_ANON_KEY');
const ownerId=Deno.env.get('GENESIS_PROTOTYPE_OWNER_ID'),origin=Deno.env.get('GENESIS_PROTOTYPE_ORIGIN');
if(!base||!key||!ownerId||!origin)throw Error('Prototype configuration unavailable');
const headers=(token)=>({apikey:key,Authorization:'Bearer '+token});
const bounded=async(response,limit)=>{
 if(!response.ok||!response.body)throw Error('Unavailable');
 const reader=response.body.getReader(),parts=[];let size=0;
 try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.length;if(size>limit)throw Error('Unavailable');parts.push(value);}}
 finally{await reader.cancel().catch(()=>{});}
 const out=new Uint8Array(size);let offset=0;for(const part of parts){out.set(part,offset);offset+=part.length;}return out;
};
const local=Deno.env.get('GENESIS_LOCAL_ONLY')==='1';
if(local&&!/^http:\/\/127\.0\.0\.1:\d+$/.test(base))throw Error('local stack required');
Deno.serve(local?{hostname:'127.0.0.1',port:8789}:{},prototypeGateway({ownerId,origin,allowLoopback:local,
 getUser:async token=>{
  const response=await fetch(base+'/auth/v1/user',{headers:headers(token),redirect:'error',cache:'no-store',signal:AbortSignal.timeout(5000)});
  const u=JSON.parse(new TextDecoder().decode(await bounded(response,32768)));
  const session=await fetch(base+'/rest/v1/rpc/prototype_session_active',{method:'POST',headers:{...headers(token),'Content-Type':'application/json'},body:'{}',redirect:'error',cache:'no-store',signal:AbortSignal.timeout(5000)});
  return JSON.parse(new TextDecoder().decode(await bounded(session,1024)))===true?u:null;
 },
 readPrivate:async(token,path)=>{
  const url=base+'/storage/v1/object/authenticated/genesis-prototype/'+path.split('/').map(encodeURIComponent).join('/');
  return bounded(await fetch(url,{headers:headers(token),redirect:'error',cache:'no-store',signal:AbortSignal.timeout(15000)}),16*1024*1024);
 }
}));
