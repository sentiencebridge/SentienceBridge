// Staged owner delivery only. No production connection or dependency here.
// Caller supplies existing Supabase client, verified owner ID and trusted
// pinned model manifest (not a manifest obtained from an unverified URL).
const bucket='genesis-private-models';
const allowed=new Set(['v1/genesis.onnx','v1/tokenizer.json','v1/manifest.json']);
const maxBytes=50*1024*1024;
const hex=bytes=>Array.from(new Uint8Array(bytes),x=>x.toString(16).padStart(2,'0')).join('');
export function privateModelLoader({client,projectUrl,publishableKey,ownerId,fetchImpl=fetch}){
 const url=new URL(projectUrl);
 if(url.protocol!=='https:'||url.pathname!=='/'||url.search||url.hash||url.username||url.password)throw Error('Invalid project URL');
 if(!/^[0-9a-f-]{36}$/i.test(ownerId))throw Error('Owner UUID required');
 if(typeof publishableKey!=='string'||!publishableKey.startsWith('sb_publishable_'))throw Error('Publishable key required');
 let epoch=0,controller=new AbortController();
 function invalidate(){epoch++;controller.abort();controller=new AbortController();}
 async function authorized(token){
  const {data,error}=await client.auth.getUser(token);
  return !error&&data?.user?.id===ownerId&&!!data.user.email_confirmed_at;
 }
 async function download(path,{sha256,bytes}){
  if(!allowed.has(path)||!Number.isInteger(bytes)||bytes<1||bytes>maxBytes||!/^[a-f0-9]{64}$/.test(sha256))throw Error('Unapproved asset');
  const generation=epoch,signal=controller.signal;
  const {data,error}=await client.auth.getSession();
  const session=data?.session;
  if(error||!session?.access_token||session.user?.id!==ownerId||!await authorized(session.access_token)||generation!==epoch)throw Error('Owner authorization required');
  const response=await fetchImpl(new URL('/storage/v1/object/authenticated/'+bucket+'/'+path,url),{headers:{apikey:publishableKey,Authorization:'Bearer '+session.access_token},cache:'no-store',redirect:'error',signal});
  if(!response.ok||generation!==epoch){await response.body?.cancel().catch(()=>{});throw Error('Private model unavailable');}
  const header=response.headers.get('Content-Length');
  if(header!==null&&Number(header)!==bytes){await response.body?.cancel().catch(()=>{});throw Error('Unexpected asset size');}
  if(!response.body)throw Error('Missing model body');
  const reader=response.body.getReader(),out=new Uint8Array(bytes);let offset=0;
  try{
   while(true){const {done,value}=await reader.read();if(generation!==epoch||signal.aborted)throw Error('Session ended');if(done)break;if(offset+value.byteLength>bytes)throw Error('Unexpected asset size');out.set(value,offset);offset+=value.byteLength;}
  }catch(e){await reader.cancel().catch(()=>{});out.fill(0);throw e;}
  finally{reader.releaseLock();}
  try{
   if(offset!==bytes||hex(await crypto.subtle.digest('SHA-256',out))!==sha256||generation!==epoch||!await authorized(session.access_token)||generation!==epoch)throw Error('Integrity or owner session check failed');
   // Re-read the current session, not merely the still-valid old JWT.
   const current=await client.auth.getSession();
   if(current.error||current.data?.session?.user?.id!==ownerId||current.data.session.access_token!==session.access_token||generation!==epoch)throw Error('Session changed during download');
   return out;
  }catch(e){out.fill(0);throw e;}
 }
 return {download,invalidate};
}
