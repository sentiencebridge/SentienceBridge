import {privateModelLoader} from './private_model_loader.mjs';
import {ownerGenesisController} from './owner_genesis_controller.mjs';
const el=id=>document.getElementById(id);
const {ownerId,apiUrl,publicKey}=window.fixtureConfig;delete window.fixtureConfig;
if(new URL(apiUrl).hostname!=='127.0.0.1'&&new URL(apiUrl).hostname!=='localhost')throw Error('Local fixture only');
const api=(path,token,options={})=>fetch(apiUrl+path,{...options,headers:{apikey:publicKey,Authorization:'Bearer '+token,...options.headers},cache:'no-store',redirect:'error'});
const owner=ownerId;let session=null;
const fragment=new URLSearchParams(location.hash.slice(1));
if(location.hash){history.replaceState(null,'',location.pathname+location.search);const access=fragment.get('access_token');if(access&&fragment.get('token_type')?.toLowerCase()==='bearer'&&!fragment.get('error'))session={access_token:access};}
// In-memory access token only; no refresh or persistent storage in fixture.
const trusted=await fetch('./trusted_assets.json').then(r=>r.json());
let user=null,listener=null,downloads=0,workerStarts=0,terminations=0,lastResult=null;
const client={auth:{
 getUser:async(token)=>{if(!token&&!session)return {data:{user:null},error:true};const credential=token||session.access_token;const r=await api('/auth/v1/user',credential);if(!r.ok)return {data:{user:null},error:true};const verified=await r.json();if(verified.id===owner){const check=await api('/storage/v1/object/authenticated/genesis-private-models/v1/manifest.json',credential);if(!check.ok)return {data:{user:null},error:true};await check.text();}if(session?.access_token===credential){session={...session,user:verified};user=verified;}return {data:{user:verified}};},
 getSession:async()=>({data:{session}}),
 onAuthStateChange:cb=>{listener=cb;return {data:{subscription:{unsubscribe(){listener=null;}}}};}
}};
const loader=privateModelLoader({client,projectUrl:'https://fixture.invalid',publishableKey:'sb_publishable_test_only',ownerId:owner,fetchImpl:(url,options)=>{

 const names={'/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx':'genesis.onnx','/storage/v1/object/authenticated/genesis-private-models/v1/tokenizer.json':'tokenizer.json'};
 const name=names[url.pathname];if(!name)return Promise.resolve(new Response('',{status:404}));
 downloads++;return api('/storage/v1/object/authenticated/genesis-private-models/v1/'+name,options.headers.Authorization.slice(7),{signal:options.signal});
}});
const ctl=ownerGenesisController({client,ownerId:owner,loader,assets:trusted.assets,manifest:trusted.manifest,workerFactory:()=>{
 const w=new Worker('./genesis_worker.mjs',{type:'module'});workerStarts++;const stop=w.terminate.bind(w);w.terminate=()=>{terminations++;stop();};return w;
},onProgress:stage=>{el('status').textContent='Loading: '+stage;console.log('Genesis worker: '+stage);},onClear:()=>{lastResult=null;el('answer').textContent='';el('context').value='';el('question').value='';el('ask').disabled=true;}});
el('load').onclick=async()=>{el('status').textContent='Loading';el('load').disabled=true;try{await ctl.start();el('status').textContent='Ready';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}finally{el('load').disabled=false;}};
el('ask').onclick=async()=>{el('status').textContent='Generating';el('ask').disabled=true;try{const r=await ctl.ask(el('context').value,el('question').value);lastResult=r;el('answer').textContent=r.answer;el('status').textContent='Unverified neural response';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}};
el('logout').onclick=async()=>{const token=session?.access_token;session=null;user=null;listener?.('SIGNED_OUT',null);const r=await api('/auth/v1/logout?scope=local',token,{method:'POST'});el('status').textContent=r.ok?'Signed out':'Logout failed';};
window.fixture={stats:()=>({downloads,workerStarts,terminations,lastResult}),requestLink:async(email)=>{const r=await fetch(apiUrl+'/auth/v1/otp',{method:'POST',headers:{apikey:publicKey,'Content-Type':'application/json'},body:JSON.stringify({email,create_user:false}),cache:'no-store',redirect:'error'});return r.ok;},redeem:async(token_hash,type)=>{if(!['email','magiclink'].includes(type))return false;const r=await fetch(apiUrl+'/auth/v1/verify',{method:'POST',headers:{apikey:publicKey,'Content-Type':'application/json'},body:JSON.stringify({token_hash,type}),cache:'no-store',redirect:'error'});if(!r.ok)return false;session=await r.json();user=session.user;listener?.('SIGNED_IN',session);return true;},testToken:()=>session?.access_token};
window.addEventListener('pagehide',()=>ctl.close());
