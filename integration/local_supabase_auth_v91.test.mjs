// Test against a real disposable Supabase stack, never a hosted URL.
import {test} from 'node:test';import assert from 'node:assert/strict';import {randomUUID,randomBytes} from 'node:crypto';
import {prototypeGateway} from './prototype_gateway_v88.mjs';
const base=process.env.API_URL,anon=process.env.ANON_KEY,admin=process.env.SERVICE_ROLE_KEY;
if(!base||!['127.0.0.1','localhost'].includes(new URL(base).hostname)||!anon||!admin)throw Error('Local stack required');
const origin='https://prototype.example',release='a'.repeat(64);
async function api(path,key,token,body,method='POST',type='application/json'){
 return fetch(base+path,{method,headers:{apikey:key,Authorization:'Bearer '+token,'Content-Type':type},...(body===undefined?{}:{body:type==='application/json'?JSON.stringify(body):body})});
}
async function user(){
 const email=randomUUID()+'@example.test',password=randomBytes(24).toString('hex');
 const r=await api('/auth/v1/admin/users',admin,admin,{email,password,email_confirm:true});assert.equal(r.ok,true);
 const u=await r.json();const s=await api('/auth/v1/token?grant_type=password',anon,anon,{email,password});assert.equal(s.ok,true);
 return {id:u.id,token:(await s.json()).access_token};
}
test('actual local GoTrue owner tokens and private storage authorization',async()=>{
 const owner=await user(),other=await user();
 const b=await api('/storage/v1/bucket',admin,admin,{id:'genesis-prototype',name:'genesis-prototype',public:false});assert.equal(b.ok,true);
 const path=release+'/context.onnx',bytes=Uint8Array.of(1,2,3,4);
 const upload=await api('/storage/v1/object/genesis-prototype/'+path,admin,admin,bytes,'POST','application/octet-stream');assert.equal(upload.ok,true);
 // The local fixture RPC is narrowly scoped: only the server-authenticated owner may activate the read policy.
 const setup=await api('/rest/v1/rpc/prototype_test_set_owner',admin,admin,{owner_id:owner.id});assert.equal(setup.ok,true);
 const userCheck=async token=>{const r=await api('/auth/v1/user',anon,token,undefined,'GET');if(!r.ok)return null;const u=await r.json();const session=await api('/rest/v1/rpc/prototype_session_active',anon,token,{});return session.ok&&await session.json()===true?u:null;};
 const readPrivate=async(token,p)=>{const r=await api('/storage/v1/object/authenticated/genesis-prototype/'+p,anon,token,undefined,'GET');if(!r.ok)throw Error('private');return new Uint8Array(await r.arrayBuffer());};
 const gateway=prototypeGateway({getUser:userCheck,readPrivate,ownerId:owner.id,origin});
 const call=token=>gateway(new Request('https://prototype.example/function',{method:'POST',headers:{origin,...(token?{authorization:'Bearer '+token}:{})},body:JSON.stringify({op:'asset',release,name:'context.onnx'})}));
 assert.equal((await call(null)).status,403);assert.equal((await call(other.token)).status,403);
 await assert.rejects(readPrivate(other.token,path));await assert.rejects(readPrivate(anon,path));
 const ok=await call(owner.token);assert.equal(ok.status,200);assert.deepEqual(new Uint8Array(await ok.arrayBuffer()),bytes);
 const logout=await api('/auth/v1/logout?scope=local',anon,owner.token,{});assert.equal(logout.ok,true);
 assert.equal((await call(owner.token)).status,403);
 await assert.rejects(readPrivate(owner.token,path));
 console.log('LOCAL_SUPABASE_AUTH_STORAGE_PASS owner nonowner anon revocation');
});
