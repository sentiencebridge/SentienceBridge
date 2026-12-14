import {chromium} from 'playwright';
import assert from 'node:assert/strict';
const origin='http://127.0.0.1:8766', b=await chromium.launch();
try {
 const p=await b.newPage({viewport:{width:390,height:844}}),errors=[];
 p.on('pageerror',e=>errors.push(e.message));
 const nav=await p.goto(origin+'/'),csp=nav.headers()['content-security-policy'];
 assert.match(csp,/script-src 'self'/);assert(!csp.includes('unsafe-eval'));
 async function submit(id,out,status=200){
  const pending=p.waitForResponse(r=>r.url()===origin+'/infer'&&r.request().method()==='POST');
  await p.locator('#'+id).click();const r=await pending;assert.equal(r.status(),status);
  const expected=await r.json(),output=p.locator('#'+out).filter({hasText:JSON.stringify(expected,null,2)});
  await output.waitFor({state:'visible'});assert.deepEqual(JSON.parse(await output.innerText()),expected);return expected;
 }
 const g=await submit('gen','gen-out');assert.equal(g.answer,'alder is now at the river .');
 const m=await submit('mem','mem-out');assert.equal(m.current_prediction,2);
 const combined=await submit('conversation','conversation-out');assert.deepEqual(combined.language,g);assert.deepEqual(combined.memory,m);
 const conditioned=await submit('memory-conversation','memory-conversation-out');assert.equal(conditioned.memory.current_prediction,2);
 const previous=await p.locator('#updates').inputValue();
 await p.fill('#updates','1');const counter=await submit('memory-conversation','memory-conversation-out');assert.equal(counter.memory.current_prediction,1);
 assert.notEqual(conditioned.language.answer,counter.language.answer);
 assert.equal(conditioned.language.answer,'alder is now at the tower .');assert.equal(counter.language.answer,'alder is now at the river .');
 await p.fill('#updates',previous);
 const dialogue=await submit('dialogue','dialogue-out');assert.equal(dialogue.answers.length,2);assert.equal(dialogue.answers[0].language.answer,'alder is now at the river .');assert.equal(dialogue.answers[1].language.answer,'alder is now at the tower .');
 const token=await p.locator('meta[name="local-token"]').getAttribute('content');
 const sessionRequest=async data=>await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data});
 const openA=await sessionRequest({operation:'session_open',subject:'alder',initial:0});const sa=(await openA.json()).session;
 const openB=await sessionRequest({operation:'session_open',subject:'alder',initial:0});const sb=(await openB.json()).session;assert.notEqual(sa,sb);
 assert.equal((await sessionRequest({operation:'session_turn',session:sa,turn:{update:2}})).status(),200);
 assert.equal((await sessionRequest({operation:'session_turn',session:sb,turn:{update:1}})).status(),200);
 const ask=async session=>await (await sessionRequest({operation:'session_turn',session,turn:{ask:'current'}})).json();
 assert.equal((await ask(sa)).language.answer,'alder is now at the tower .');assert.equal((await ask(sb)).language.answer,'alder is now at the river .');
 assert.equal((await sessionRequest({operation:'session_close',session:sa})).status(),200);assert.equal((await sessionRequest({operation:'session_turn',session:sa,turn:{ask:'current'}})).status(),400);assert.equal((await ask(sb)).memory.current_prediction,1);
 await sessionRequest({operation:'session_close',session:sb});
 const multi=await sessionRequest({operation:'multi_open',initials:{alder:0,birch:1}});assert.equal(multi.status(),200);const sm=(await multi.json()).session;
 const mt=(subject,turn)=>sessionRequest({operation:'multi_turn',session:sm,subject,turn});
 assert.equal((await mt('alder',{update:2})).status(),200);
 assert.equal((await (await mt('birch',{ask:'current'})).json()).memory.current_prediction,1);
 assert.equal((await (await mt('alder',{ask:'current'})).json()).language.answer,'alder is now at the tower .');
 assert.equal((await mt('birch',{update:0})).status(),200);
 assert.equal((await (await mt('alder',{ask:'current'})).json()).memory.current_prediction,2);
 assert.equal((await (await mt('birch',{ask:'current'})).json()).memory.current_prediction,0);
 assert.equal((await mt('unknown',{ask:'current'})).status(),400);
 assert.equal((await sessionRequest({operation:'session_turn',session:sm,turn:{ask:'current'}})).status(),400);
 await sessionRequest({operation:'multi_close',session:sm});assert.equal((await mt('alder',{ask:'current'})).status(),400);
 // Exercise real V9 interface controls, not just its HTTP route.
 async function clickMulti(id,expect){await p.click('#'+id);await p.locator('#multi-out').filter({hasText:expect}).waitFor({state:'visible'})}
 await clickMulti('multi-open','Session opened');await p.selectOption('#multi-subject','alder');await p.selectOption('#multi-place','2');await clickMulti('multi-update','updated');
 await clickMulti('multi-ask','alder is now at the tower');
 await p.selectOption('#multi-subject','birch');await clickMulti('multi-ask','birch');
 assert.equal(JSON.parse(await p.locator('#multi-out').innerText()).memory.current_prediction,1);
 await clickMulti('multi-close','Session closed');
 // Exhaustive current-location combinations for two independent neural recalls.
 let correctJoint=0,correctRecall=0;
 for(let a=0;a<3;a++)for(let b=0;b<3;b++){
  const open=await sessionRequest({operation:'multi_open',initials:{alder:(a+1)%3,birch:(b+1)%3}}),sid=(await open.json()).session;
  for(const [subject,value] of [['alder',a],['birch',b]])assert.equal((await sessionRequest({operation:'multi_turn',session:sid,subject,turn:{update:value}})).status(),200);
  const res=await sessionRequest({operation:'joint_recall',session:sid});assert.equal(res.status(),200);const v=await res.json(),places=['grove','river','tower'];
  for(const [subject,value] of [['alder',a],['birch',b]]){correctRecall+=Number(v.memory[subject].current_prediction===value);correctJoint+=Number(v.answers[subject].answer===subject+' is now at the '+places[value]+' .')}
  const cmp=await sessionRequest({operation:'compare_recall',session:sid});assert.equal(cmp.status(),200);const rel=await cmp.json();assert.equal(rel.same_location,a===b);assert.equal(rel.learned_same_location,a===b);
  await sessionRequest({operation:'multi_close',session:sid});
 }
 assert.equal(correctRecall,18);console.log('CORE_V13_JOINT_AND_LEARNED_RELATION '+JSON.stringify({recall:correctRecall,language:correctJoint,n:18}));
 let tripleCorrect=0;
 for(let a=0;a<3;a++)for(let b=0;b<3;b++)for(let c=0;c<3;c++){
  const res=await sessionRequest({operation:'triple_relation',histories:[a,b,c].map(v=>({initial:(v+1)%3,updates:[2,1,0,v]}))});
  assert.equal(res.status(),200);const d=await res.json();assert.deepEqual(d.recalls,[a,b,c]);tripleCorrect+=Number(d.learned_distinct_locations===new Set([a,b,c]).size);
 }
 assert.equal(tripleCorrect,27);console.log('CORE_V14_TRIPLE_API '+tripleCorrect+'/27');
 const original=await p.locator('#target').inputValue(),r=await submit('reason','reason-out');
 assert.equal(r.prediction,5);assert.equal(r.neural_language.length,2);
 await p.fill('#target','0');assert.equal(typeof (await submit('reason','reason-out',400)).error,'string');
 await p.fill('#target',original);assert.deepEqual(await submit('reason','reason-out'),r);
 const forbidden=await p.request.post(origin+'/infer',{headers:{Origin:origin},data:{operation:'eden',initial:0,updates:[]}});
 assert.equal(forbidden.status(),403);

 const request={operation:'eden',initial:0,updates:[]};
 for(const headers of [{Origin:'http://example.invalid','X-Local-Token':token},{Origin:origin,'X-Local-Token':'wrong'},{'X-Local-Token':token}]){
  assert.equal((await p.request.post(origin+'/infer',{headers,data:request})).status(),403);
 }
 const invalid=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'eden',initial:0,updates:[],padding:'x'.repeat(4096)}});
 assert.equal(invalid.status(),400);
 const malformed=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token,'Content-Type':'application/json'},data:'{"operation":'});
 assert.equal(malformed.status(),400);
 const unknown=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'unsupported'}});
 assert.equal(unknown.status(),400);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const badType=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token,'Content-Type':'text/plain'},data:JSON.stringify(request)});assert.equal(badType.status(),400);
 const unusual=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':'\u00e9'},data:request});assert.equal(unusual.status(),403);
 assert.deepEqual(await submit('mem','mem-out'),m);
 for(const data of ['{"operation":"eden","initial":0,"initial":1,"updates":[]}','{"operation":"eden","initial":NaN,"updates":[]}']){
  const invalid=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token,'Content-Type':'application/json'},data});assert.equal(invalid.status(),400);
 }
 assert.deepEqual(await submit('mem','mem-out'),m);
 const invalidCombined=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'conversation',prompt:'hi',initial:0,updates:[],extra:1}});assert.equal(invalidCombined.status(),400);
 const reload=await p.reload();assert.equal(reload.headers()['cache-control'],'no-store');
 assert.equal(await p.locator('meta[name="local-token"]').getAttribute('content'),token);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const desktop=await b.newPage({viewport:{width:1280,height:720}});
 try{await desktop.goto(origin+'/');await desktop.locator('#gen').focus();await desktop.keyboard.press('Enter');await desktop.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});}finally{await desktop.close();}
 const unsupported=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'genesis',prompt:'unrecognizedword'}});
 assert.equal(unsupported.status(),200);assert.equal((await unsupported.json()).answer,null);
 const badMemory=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'eden',initial:0,updates:[3]}});
 assert.equal(badMemory.status(),400);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const bound=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'eden',initial:0,updates:Array(128).fill(2)}});
 assert.equal(bound.status(),200);assert.equal((await bound.json()).current_prediction,2);
 const excess=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'eden',initial:0,updates:Array(129).fill(2)}});
 assert.equal(excess.status(),400);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const reqs=[{operation:'eden',initial:0,updates:[1]},{operation:'eden',initial:2,updates:[0]},{operation:'eden',initial:1,updates:[2]}];
 const responses=await Promise.all(reqs.map(data=>p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data})));
 for(let i=0;i<responses.length;i++){assert.equal(responses[i].status(),200);const r=await responses[i].json();assert.equal(r.initial_prediction,reqs[i].initial);assert.equal(r.current_prediction,reqs[i].updates[0]);}
 const invalidCases=[{operation:'eden',initial:true,updates:[1]},{operation:'eden',initial:0,updates:['1']},{operation:'genesis',prompt:'x'.repeat(401)},{operation:'omega',observations:[[0,0],[0,1],[2,2],[3,3],[4,4]],target:5}];
 for(const data of invalidCases){const response=await p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data});assert.equal(response.status(),400);}
 assert.deepEqual(await submit('mem','mem-out'),m);
 const other=await b.newContext();
 try{const page=await other.newPage();const res=await page.request.post(origin+'/infer',{headers:{Origin:origin},data:{operation:'eden',initial:0,updates:[2]}});assert.equal(res.status(),403);}finally{await other.close();}
 assert.deepEqual(await submit('mem','mem-out'),m);
 const invalidAuth=await Promise.all(['','invalid','x'.repeat(256)].map(t=>p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':t},data:{operation:'eden',initial:0,updates:[1]}})));
 for(const response of invalidAuth)assert.equal(response.status(),403);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const mixed=await Promise.all([p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':token},data:{operation:'eden',initial:2,updates:[1,0]}}),p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':'invalid'},data:{operation:'eden',initial:1,updates:[2]}})]);
 assert.equal(mixed[0].status(),200);assert.equal((await mixed[0].json()).current_prediction,0);assert.equal(mixed[1].status(),403);
 assert.deepEqual(await submit('mem','mem-out'),m);
 const mobile=await b.newPage({viewport:{width:360,height:800},isMobile:true,hasTouch:true});
 try{await mobile.goto(origin+'/');await mobile.locator('#gen').tap();await mobile.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});assert(await mobile.locator('#gen-out').isVisible());}finally{await mobile.close();}
 const narrow=await b.newPage({viewport:{width:320,height:640},isMobile:true,hasTouch:true});
 try{await narrow.goto(origin+'/');await narrow.locator('#gen').tap();await narrow.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});await narrow.reload();await narrow.locator('#gen').tap();await narrow.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});}finally{await narrow.close();}
 const landscape=await b.newPage({viewport:{width:800,height:360},isMobile:true,hasTouch:true});
 try{await landscape.goto(origin+'/');await landscape.locator('#gen').tap();await landscape.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});await landscape.setViewportSize({width:360,height:800});await landscape.locator('#gen').tap();await landscape.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});}finally{await landscape.close();}
 const phone=await b.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 try{await phone.goto(origin+'/');await phone.locator('#gen').tap();await phone.locator('#gen-out').filter({hasText:g.answer}).waitFor({state:'visible'});await phone.locator('#mem').tap();await phone.locator('#mem-out').filter({hasText:String(m.current_prediction)}).waitFor({state:'visible'});}finally{await phone.close();}
 const handheld=await b.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 try{await handheld.goto(origin+'/');const pending=handheld.waitForResponse(x=>x.url()===origin+'/infer'&&x.request().method()==='POST');await handheld.locator('#reason').tap();const res=await pending;assert.equal(res.status(),200);assert.equal((await res.json()).prediction,r.prediction);await handheld.locator('#reason-out').filter({hasText:JSON.stringify(r,null,2)}).waitFor({state:'visible'});}finally{await handheld.close();}
 const recovery=await b.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 try{await recovery.goto(origin+'/');const initial=await recovery.locator('#target').inputValue();await recovery.locator('#target').fill('0');let pending=recovery.waitForResponse(x=>x.url()===origin+'/infer'&&x.request().method()==='POST');await recovery.locator('#reason').tap();assert.equal((await pending).status(),400);await recovery.locator('#target').fill(initial);pending=recovery.waitForResponse(x=>x.url()===origin+'/infer'&&x.request().method()==='POST');await recovery.locator('#reason').tap();const res=await pending;assert.equal(res.status(),200);assert.deepEqual(await res.json(),r);await recovery.locator('#reason-out').filter({hasText:JSON.stringify(r,null,2)}).waitFor({state:'visible'});}finally{await recovery.close();}
 const pair=await Promise.all([b.newPage({viewport:{width:360,height:800},isMobile:true,hasTouch:true}),b.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true})]);
 try{await Promise.all(pair.map(p=>p.goto(origin+'/')));const checks=pair.map(async(p,i)=>{const pending=p.waitForResponse(x=>x.url()===origin+'/infer'&&x.request().method()==='POST');await p.locator(i?'#mem':'#gen').tap();const response=await pending;assert.equal(response.status(),200);assert.deepEqual(await response.json(),i?m:g)});await Promise.all(checks);}finally{await Promise.all(pair.map(p=>p.close()));}
 // Verify malformed requests in one context cannot disrupt valid inference in another.
 const isolation=await b.newPage({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 try{await isolation.goto(origin+'/');const it=await isolation.locator('meta[name="local-token"]').getAttribute('content');const pending=isolation.waitForResponse(x=>x.url()===origin+'/infer'&&x.request().method()==='POST');await isolation.locator('#mem').tap();const bad=p.request.post(origin+'/infer',{headers:{Origin:origin,'X-Local-Token':'invalid'},data:{operation:'eden',initial:0,updates:[2]}});const [good,denied]=await Promise.all([pending,bad]);assert.equal(good.status(),200);assert.deepEqual(await good.json(),m);assert.equal(denied.status(),403);}finally{await isolation.close();}
 assert.equal(errors.length,0);
 await p.screenshot({path:'/tmp/core-ui.png',fullPage:true});
 console.log('Neural core browser: real language, memory, Omega prediction, invalid input, recovery, missing/wrong token, cross-origin, oversized and malformed request rejection, unsupported operation, reload, desktop keyboard interaction, unsupported vocabulary and memory bounds including 128 writes, concurrent independent memory requests, invalid types and duplicate reasoning observations, unauthenticated separate context, concurrent invalid-token rejection, mixed authorized and unauthorized requests, mobile touch inference, narrow mobile reload recovery, landscape and portrait resize, mobile language and memory switching, mobile integrated reasoning and malformed-input recovery, concurrent separate mobile browser contexts, mixed mobile inference and invalid-token isolation and CSP passed');
}finally{await b.close();}
