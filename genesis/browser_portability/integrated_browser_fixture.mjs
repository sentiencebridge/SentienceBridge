import {privateModelLoader} from './private_model_loader.mjs';
import {ownerGenesisController} from './owner_genesis_controller.mjs';
const el=id=>document.getElementById(id);
const owner='11111111-1111-4111-8111-111111111111',other='22222222-2222-4222-8222-222222222222';
const trusted=await fetch('./trusted_assets.json').then(r=>r.json());
let user={id:owner,email_confirmed_at:'fixture'},listener=null,downloads=0,workerStarts=0,terminations=0,lastResult=null;
const client={auth:{
 getUser:async()=>({data:{user}}),
 getSession:async()=>({data:{session:user?{user,access_token:'local-test-token'}:null}}),
 onAuthStateChange:cb=>{listener=cb;return {data:{subscription:{unsubscribe(){listener=null;}}}};}
}};
const loader=privateModelLoader({client,projectUrl:'https://fixture.invalid',publishableKey:'sb_publishable_test_only',ownerId:owner,fetchImpl:(url,options)=>{
 if(user?.id!==owner||options.headers.Authorization!=='Bearer local-test-token')return Promise.resolve(new Response('',{status:403}));
 const names={'/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx':'genesis.onnx','/storage/v1/object/authenticated/genesis-private-models/v1/tokenizer.json':'tokenizer.json'};
 const name=names[url.pathname];if(!name)return Promise.resolve(new Response('',{status:404}));
 downloads++;return fetch('./'+name,{cache:'no-store',signal:options.signal});
}});
const ctl=ownerGenesisController({client,ownerId:owner,loader,assets:trusted.assets,manifest:trusted.manifest,workerFactory:()=>{
 const w=new Worker('./genesis_worker.mjs',{type:'module'});workerStarts++;const stop=w.terminate.bind(w);w.terminate=()=>{terminations++;stop();};return w;
},onProgress:stage=>{el('status').textContent='Loading: '+stage;console.log('Genesis worker: '+stage);},onClear:()=>{lastResult=null;el('answer').textContent='';el('context').value='';el('question').value='';el('ask').disabled=true;}});
el('load').onclick=async()=>{el('status').textContent='Loading';el('load').disabled=true;try{await ctl.start();el('status').textContent='Ready';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}finally{el('load').disabled=false;}};
el('ask').onclick=async()=>{el('status').textContent='Generating';el('ask').disabled=true;try{const r=await ctl.ask(el('context').value,el('question').value);lastResult=r;el('answer').textContent=r.answer;el('status').textContent='Unverified neural response';el('ask').disabled=false;}catch(e){el('status').textContent='Error: '+e.message;}};
el('logout').onclick=()=>{user=null;listener?.('SIGNED_OUT',null);el('status').textContent='Signed out';};
window.fixture={stats:()=>({downloads,workerStarts,terminations,lastResult}),nonowner:()=>{user={id:other,email_confirmed_at:'fixture'};listener?.('SIGNED_IN',{user});},owner:()=>{user={id:owner,email_confirmed_at:'fixture'};listener?.('SIGNED_IN',{user});}};
window.addEventListener('pagehide',()=>ctl.close());
