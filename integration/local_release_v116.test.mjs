import test from 'node:test';import assert from 'node:assert/strict';import {randomUUID,randomBytes,createHash} from 'node:crypto';import {readFile} from 'node:fs/promises';import {join} from 'node:path';import {verifyRelease} from './release-integrity-v115.mjs';
const base=process.env.API_URL,anon=process.env.ANON_KEY,admin=process.env.SERVICE_ROLE_KEY;
if(!base||!['127.0.0.1','localhost'].includes(new URL(base).hostname)||!anon||!admin)throw Error('local only');
async function api(path,key,token,body,method='POST',type='application/json'){return fetch(base+path,{method,headers:{apikey:key,Authorization:'Bearer '+token,'Content-Type':type},...(body===undefined?{}:{body:type==='application/json'?JSON.stringify(body):body})});}
async function user(){const email=randomUUID()+'@example.test',password=randomBytes(24).toString('hex');const r=await api('/auth/v1/admin/users',admin,admin,{email,password,email_confirm:true});assert.ok(r.ok);const u=await r.json(),s=await api('/auth/v1/token?grant_type=password',anon,anon,{email,password});assert.ok(s.ok);return {id:u.id,token:(await s.json()).access_token};}
test('private schema candidate, owner-only storage, unrelated policy unchanged',async()=>{
 const model=await readFile(join(process.env.MODEL_DIR,'memory.onnx'));const fixture=await readFile(join(process.env.MODEL_DIR,'memory.json'));const files=new Map([['memory.onnx',model],['memory.json',fixture]]);const manifest=[...files].map(([name,b])=>({name,bytes:b.length,sha256:createHash('sha256').update(b).digest('hex')}));assert.ok(verifyRelease(manifest,files));
 const owner=await user(),other=await user();assert.ok((await api('/rest/v1/rpc/prototype_test_set_owner',admin,admin,{owner_id:owner.id})).ok);
 for(const id of ['genesis-prototype','unrelated-fixture']){assert.ok((await api('/storage/v1/bucket',admin,admin,{id,name:id,public:false})).ok);assert.ok((await api('/storage/v1/object/'+id+'/model.bin',admin,admin,new TextEncoder().encode('fixture'),'POST','application/octet-stream')).ok);}
 for(const [name,b] of files)assert.ok((await api('/storage/v1/object/genesis-prototype/'+name,admin,admin,b,'POST','application/octet-stream')).ok);
 const fetched=new Map();for(const [name] of files){const p='/storage/v1/object/authenticated/genesis-prototype/'+name;const a=await api(p,anon,owner.token,undefined,'GET');assert.ok(a.ok);fetched.set(name,Buffer.from(await a.arrayBuffer()));assert.equal((await api(p,anon,other.token,undefined,'GET')).ok,false);assert.equal((await api(p,anon,anon,undefined,'GET')).ok,false);}assert.ok(verifyRelease(manifest,fetched));
 const path='/storage/v1/object/authenticated/genesis-prototype/model.bin',otherPath='/storage/v1/object/authenticated/unrelated-fixture/model.bin';
 assert.ok((await api(path,anon,owner.token,undefined,'GET')).ok);assert.equal((await api(path,anon,other.token,undefined,'GET')).ok,false);assert.equal((await api(path,anon,anon,undefined,'GET')).ok,false);
 assert.ok((await api(otherPath,anon,other.token,undefined,'GET')).ok);
 const write='/storage/v1/object/genesis-prototype/model.bin';
 await api(write,anon,owner.token,new TextEncoder().encode('tamper'),'PUT','application/octet-stream');await api(write,anon,owner.token,undefined,'DELETE');
 assert.equal(await (await api(path,anon,owner.token,undefined,'GET')).text(),'fixture');
 assert.equal((await api('/rest/v1/rpc/session_active',anon,owner.token,{})).ok,false);
 assert.ok((await api('/auth/v1/logout?scope=local',anon,owner.token,{})).ok);
 assert.equal((await api(path,anon,owner.token,undefined,'GET')).ok,false);
 for(const [name] of files)assert.equal((await api('/storage/v1/object/authenticated/genesis-prototype/'+name,anon,owner.token,undefined,'GET')).ok,false);
 console.log(JSON.stringify({protocol:'private-hosting-v116-real-release',verified_assets:files.size,model_bytes:model.length,release_integrity:true,owner:true,nonowner_denied:true,anon_denied:true,mutation_protected:true,revoked_denied:true,unrelated_unchanged:true,authority:false}));
});
