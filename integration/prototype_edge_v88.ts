// Staged Edge Function adapter; deploy only into an isolated Supabase project.
import {prototypeGateway} from './prototype_gateway_v88.mjs';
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
Deno.serve(prototypeGateway({ownerId,origin,
 getUser:async token=>{
  const response=await fetch(base+'/auth/v1/user',{headers:headers(token),redirect:'error',cache:'no-store',signal:AbortSignal.timeout(5000)});
  return JSON.parse(new TextDecoder().decode(await bounded(response,32768)));
 },
 readPrivate:async(token,path)=>{
  const url=base+'/storage/v1/object/authenticated/genesis-prototype/'+path.split('/').map(encodeURIComponent).join('/');
  return bounded(await fetch(url,{headers:headers(token),redirect:'error',cache:'no-store',signal:AbortSignal.timeout(15000)}),16*1024*1024);
 }
}));
