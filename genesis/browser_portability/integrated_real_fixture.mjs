import {privateModelLoader} from './private_model_loader.mjs';
import {ownerGenesisController} from './owner_genesis_controller.mjs';
const el=id=>document.getElementById(id);
const sessions=await fetch('./fixture-sessions',{cache:'no-store'}).then(r=>r.json());
const owner=sessions.owner.user.id,other=sessions.other.user.id;let session=sessions.owner;
const trusted=await fetch('./trusted_assets.json').then(r=>r.json());
let user=session.user,listener=null,downloads=0,workerStarts=0,terminations=0,lastResult=null;
const client={auth:{
 getUser:async(token)=>{if(!token&&!session)return {data:{user:null},error:true};const r=await fetch('./fixture-user',{headers:{Authorization:'Bearer '+(token||session.access_token)},cache:'no-store'});return r.ok?{data:{user:await r.json()}}:{data:{user:null},error:true};},
 getSession:async()=>({data:{session}}),
 onAuthStateChange:cb=>{listener=cb;return {data:{subscription:{unsubscribe(){listener=null;}}}};}
}};
const loader=privateModelLoader({client,projectUrl:'https://fixture.invalid',publishableKey:'sb_publishable_test_only',ownerId:owner,fetchImpl:(url,options)=>{

 const names={'/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx':'genesis.onnx','/storage/v1/object/authenticated/genesis-private-models/v1/tokenizer.json':'tokenizer.json'};
 const name=names[url.pathname];if(!name)return Promise.resolve(new Response('',{status:404}));
 downloads++;return fetch('./fixture-storage/'+name,{headers:{Authorization:options.headers.Authorization},cache:'no-store',signal:options.signal});
}});
const ctl=ownerGenesisController({client,ownerId:owner,loader,assets:trusted.assets,manifest:trusted.manifest,workerFactory:()=>{
 const w=new Worker('./genesis_worker.mjs',{type:'module'});workerStarts++;const stop=w.terminate.bind(w);w.terminate=()=>{terminations++;stop();};return w;
},onProgress:stage=>{el('status').textContent='Loading: '+stage;console.log('Genesis worker: '+stage);},onClear:()=>{lastResult=null;el('answer').textContent='';el('context').value='';el('question').value='';el('ask').disabled=true;}});
el('load').onclick=async()=>{el('status').textContent='Loading';el('load').disabled=true;try{await ctl.start();el('status').textContent='Ready';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}finally{el('load').disabled=false;}};
el('ask').onclick=async()=>{el('status').textContent='Generating';el('ask').disabled=true;try{const r=await ctl.ask(el('context').value,el('question').value);lastResult=r;el('answer').textContent=r.answer;el('status').textContent='Unverified neural response';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}};
el('logout').onclick=async()=>{const token=session?.access_token;session=null;user=null;listener?.('SIGNED_OUT',null);const r=await fetch('./fixture-logout',{method:'POST',headers:{Authorization:'Bearer '+token},cache:'no-store'});el('status').textContent=r.ok?'Signed out':'Logout failed';};
window.fixture={stats:()=>({downloads,workerStarts,terminations,lastResult}),nonowner:()=>{session=sessions.other;user=session.user;listener?.('SIGNED_IN',{user});},owner:()=>{session=sessions.owner;user=session.user;listener?.('SIGNED_IN',{user});}};
window.addEventListener('pagehide',()=>ctl.close());
