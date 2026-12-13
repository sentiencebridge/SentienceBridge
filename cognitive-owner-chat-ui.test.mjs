import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const code=fs.readFileSync(new URL('./cognitive-owner-chat-ui.mjs',import.meta.url),'utf8')
 .replace(/^import .*;\n/m,'')
 .replace(/^const client=createClient.*;\n/m,'');
function deferred(){let resolve;const promise=new Promise(r=>resolve=r);return {promise,resolve}}
const tick=()=>new Promise(r=>setImmediate(r));
function node(){
 return {hidden:false,checked:false,disabled:false,value:'',textContent:'',children:[],handlers:{},
 addEventListener(k,fn){this.handlers[k]=fn},append(...x){this.children.push(...x)},
 replaceChildren(){this.children=[]},focus(){},style:{},querySelector(){return this.button??=node()}};
}
async function harness(){
 const nodes=new Map();const get=id=>{if(!nodes.has(id))nodes.set(id,node());return nodes.get(id)};
 const requests=[];let authEvent;let user={email:'contact@sentiencebridge.org',email_confirmed_at:'verified'};
 const client={auth:{getUser:async()=>({data:{user}}),onAuthStateChange(fn){authEvent=fn},signOut:async()=>{user=null;authEvent('SIGNED_OUT');return {error:null}}},
 functions:{invoke(name,args){const d=deferred();requests.push({name,args,...d});return d.promise}}};
 vm.runInNewContext(code,{client,document:{getElementById:get,createElement:node,createTextNode:s=>s},queueMicrotask,URL,Date});
 await tick();
 const submit=async question=>{get('chat-question').value=question;return get('chat-form').handlers.submit({preventDefault(){},target:get('chat-form')})};
 return {get,requests,submit,authEvent};
}
test('ordinary authorized reply is shown and context is reused',async()=>{
 const h=await harness();
 assert.equal(h.get('chat-panel').hidden,false);
 const first=h.submit('first');
 h.requests[0].resolve({data:{answer:'answer',context:{terms:['first']}}});await first;
 assert.equal(h.get('chat-log').children.length,3);
 const second=h.submit('second');
 assert.equal(h.requests[1].args.body.context.terms[0],'first');
 h.requests[1].resolve({data:{answer:'second answer'}});await second;
});
test('clear invalidates in-flight reply and conversation context',async()=>{
 const h=await harness();const pending=h.submit('private question');
 h.get('clear-chat').handlers.click();
 h.requests[0].resolve({data:{answer:'private answer',context:{terms:['private']}}});await pending;
 assert.equal(h.get('chat-log').children.length,0);
 const next=h.submit('new question');
 assert.equal(h.requests[1].args.body.context.terms.length,0);
 h.requests[1].resolve({data:{answer:'new answer'}});await next;
});
test('sign-out invalidates in-flight reply and prevents later submissions',async()=>{
 const h=await harness();const pending=h.submit('private question');
 await h.get('signout').handlers.click();
 h.requests[0].resolve({data:{answer:'private answer',context:{terms:['private']}}});await pending;
 assert.equal(h.get('chat-panel').hidden,true);
 assert.equal(h.get('reasoning-panel').hidden,true);
 assert.equal(h.get('chat-log').children.length,0);
 await h.submit('unauthorized');assert.equal(h.requests.length,1);
});
test('late errors do not repopulate cleared chat',async()=>{
 const h=await harness();const pending=h.submit('first');
 h.get('clear-chat').handlers.click();
 h.requests[0].resolve({error:new Error('failed')});await pending;
 assert.equal(h.get('chat-log').children.length,0);
});
test('remote sign-out locks panels and invalidates pending request',async()=>{
 const h=await harness();const pending=h.submit('first');h.authEvent('SIGNED_OUT');
 h.requests[0].resolve({data:{answer:'private'}});await pending;
 assert.equal(h.get('chat-log').children.length,0);
 assert.equal(h.get('chat-panel').hidden,true);
});
