from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright,expect
from functools import partial
from pathlib import Path
root=Path(__file__).parent/'dist'
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)));Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  ctx=b.new_context(viewport={'width':390,'height':844},device_scale_factor=1,has_touch=True)
  page=ctx.new_page();errors=[];external=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.add_init_script("""(()=>{window.padAxes=[0,0];window.padButtons=[];window.padReads=0;Object.defineProperty(navigator,'getGamepads',{value:()=>{window.padReads++;return [{connected:true,mapping:'standard',index:0,id:'synthetic standard gamepad',axes:window.padAxes,buttons:Array.from({length:16},(_,i)=>({pressed:window.padButtons.includes(i)}))}];}});})();""")
  page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
  assert page.evaluate("typeof window.padReads==='number'"), 'gamepad init script not executed'
  expect(page.locator('#npc-ask')).to_be_enabled(timeout=45000);expect(page.locator('#duel')).to_be_enabled()
  page.evaluate("()=>navigator.serviceWorker.ready");page.wait_for_function("navigator.serviceWorker.controller!==null",timeout=45000)
  ctx.set_offline(True);page.reload();expect(page.locator('#npc-ask')).to_be_enabled(timeout=45000);expect(page.locator('#duel')).to_be_enabled()
  page.locator('#npc-question').fill('what is my quest');page.locator('#npc-question').press('Space');assert page.locator('#npc-question').input_value().endswith(' ')
  page.locator('#npc-question').fill('what is my quest')
  page.locator('[data-move=up]').dispatch_event('pointerdown',{'pointerId':1}) if False else None
  page.bring_to_front();page.locator('#interact').focus()
  page.wait_for_function("document.hasFocus() && document.activeElement.id==='interact'")
  assert page.evaluate("typeof window.padReads==='number'"), 'offline gamepad init missing'
  def polls(n=4):
   old=page.evaluate("window.padReads")
   page.wait_for_function("(old)=>window.padReads>=old+4",arg=old,timeout=15000)
  polls()
  page.evaluate("()=>window.padAxes=[0,-1]")
  try:page.wait_for_function("()=>{const m=document.querySelector('#status').textContent.match(/Mira distance: ([0-9.]+)/);return m&&Number(m[1])<2.5}",timeout=20000)
  finally:page.evaluate("()=>window.padAxes=[0,0]")
  polls();page.evaluate("()=>window.padButtons=[2]");polls();page.evaluate("()=>window.padButtons=[]");polls()
  expect(page.locator('#status')).to_contain_text('active')
  page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira: protect the grove from undead',timeout=15000)
  page.locator('#npc-question').fill('repeat that');page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira: protect the grove from undead',timeout=15000)
  page.locator('#duel').click();expect(page.locator('#neural')).to_contain_text('Neural decision',timeout=10000)
  page.evaluate("()=>window.padButtons=[5]");polls();page.evaluate("()=>window.padButtons=[]");polls()
  expect(page.locator('[data-style=range]')).to_have_attribute('aria-pressed','true')
  page.evaluate("()=>window.padButtons=[0]")
  try:expect(page.locator('#skills')).to_contain_text('range Lv 1 (6 XP)',timeout=15000)
  finally:page.evaluate("()=>window.padButtons=[]")
  page.locator('#exit-duel').click();expect(page.locator('#status')).to_contain_text('Undead remaining: 6');expect(page.locator('#status')).to_contain_text('Grove quest: active');expect(page.locator('#skills')).to_contain_text('range Lv 1 (0 XP)')
  checks=page.evaluate("""async()=>{const {openNpc,npcReply}=await import('./npc-v10.mjs');const model=await openNpc(ort);try{return [await npcReply(ort,model,{name:'mira',state:'complete',kills:3},'report my progress'),await npcReply(ort,model,{name:'mira',state:'complete',kills:5},'report my progress')]}finally{await model.session.release()}}""")
  assert checks[0]=='you defeated three undead quest complete',checks
  assert checks[1] is None,checks
  stale=page.evaluate("""async()=>{const {createDialogueV14}=await import('./npc-v14.mjs');let resolve;const d=createDialogueV14(()=>new Promise(r=>resolve=r));const s={name:'mira',state:'active',kills:0};const p=d.ask(null,null,s,'quest',1);d.reset();resolve('stale');return await p;}""")
  assert stale is None
  follow=page.evaluate("""async()=>{const {createDialogueV16}=await import('./npc-v16.mjs');const d=createDialogueV16(async(_o,_m,_s,q)=>q);return await d.ask(null,null,{name:'mira',state:'active',kills:1},'what about my progress',1);}""")
  assert follow=='report my progress'
  quest=page.evaluate("""async()=>{const {createDialogueV17}=await import('./npc-v17.mjs');const d=createDialogueV17(async(_o,_m,_s,q)=>q);return await d.ask(null,null,{name:'mira',state:'active',kills:1},'remind me of my quest',1);}""")
  assert quest=='what is my quest'
  objective=page.evaluate("""async()=>{const {createDialogueV18}=await import('./npc-v18.mjs');const d=createDialogueV18(async(_o,_m,_s,q)=>q);return await d.ask(null,null,{name:'mira',state:'active',kills:1},'what is our objective',1);}""")
  assert objective=='what is my quest'
  mem=page.evaluate("""async()=>{const {createDialogueV19}=await import('./npc-v19.mjs');const d=createDialogueV19(async(_o,_m,_s,q)=>q);const s={name:'mira',state:'active',kills:1};for(let i=0;i<12;i++)await d.ask(null,null,s,'quest '+i,1);const n=d.history().length;d.reset();return [n,d.history().length];}""")
  assert mem==[8,0]
  journal=page.evaluate("""async()=>{const {journalV20}=await import('./npc-v20.mjs');const j=journalV20(localStorage);j.clear();j.save([{question:'quest',answer:'fixture'}]);const r=journalV20(localStorage).read();j.clear();return [r.length,r[0].answer,j.read().length];}""")
  assert journal==[1,'fixture',0]
  objectives=page.evaluate("""async()=>{const {questObjectiveV21}=await import('./npc-v21.mjs');return [questObjectiveV21('active',1),questObjectiveV21('active',3),questObjectiveV21('complete',3)];}""")
  assert objectives==['Defeat 2 more undead.','Return to Mira to complete the quest.','Quest complete.']
  page.locator('#quest-objective').click();expect(page.locator('#quest-objective-result')).not_to_be_empty()
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {supplyQuest}=await import('./supply-quest-v22.mjs');const s=fresh();s.player.x=s.npc.x;s.player.z=s.npc.z;supplyQuest(s,'interact');s.player.wood=2;s.player.ore=1;supplyQuest(s,'interact');supplyQuest(s,'interact');return s.player.gold===15&&s.player.wood===0&&s.player.ore===0&&s.supplyQuest==='complete';}""")
  page.locator('#supply-status').click();expect(page.locator('#supply-result')).to_contain_text('Ask Mira')
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {achievementStore}=await import('./achievements-v23.mjs');const s=fresh(),a=achievementStore(localStorage);a.clear();s.supplyQuest='complete';a.save(s);const r=achievementStore(localStorage).read();a.clear();return r.join(',')==='supply-helper'&&fresh().player.gold===0&&a.read().length===0;}""")
  page.locator('#achievement-save').click();expect(page.locator('#achievement-result')).to_contain_text('No saved achievements')
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {wardQuest}=await import('./ward-quest-v24.mjs');const s=fresh();s.player.x=s.npc.x;s.player.z=s.npc.z;if(!wardQuest(s,'interact').includes('supply quest'))return false;s.supplyQuest='complete';wardQuest(s,'interact');s.player.wood=3;s.player.ore=2;wardQuest(s,'interact');wardQuest(s,'interact');return s.player.gold===25&&s.player.wood===0&&s.player.ore===0&&s.wardQuest==='complete';}""")
  page.locator('#ward-status').click();expect(page.locator('#ward-result')).to_contain_text('supply quest first')
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {restorationQuest}=await import('./restoration-v25.mjs');const s=fresh();s.player.x=s.npc.x;s.player.z=s.npc.z;if(!restorationQuest(s,'interact').includes('ward quest'))return false;s.wardQuest='complete';restorationQuest(s,'interact');s.player.wood=2;s.player.ore=3;restorationQuest(s,'interact');restorationQuest(s,'interact');return s.player.gold===35&&s.player.wood===0&&s.player.ore===0&&s.restorationQuest==='complete';}""")
  page.locator('#restoration-status').click();expect(page.locator('#restoration-result')).to_contain_text('ward quest first')
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {progressionV26,saveJournalV26,readJournalV26}=await import('./progression-v26.mjs');const s=fresh();s.supplyQuest='complete';s.wardQuest='complete';const p=progressionV26(s);return p.completed===2&&saveJournalV26(s,localStorage)&&readJournalV26(localStorage).completed===2&&fresh().player.gold===0;}""")
  page.locator('#progression-status').click();expect(page.locator('#progression-result')).to_contain_text('/3 quests completed')
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v9.mjs');const {questDialogue34}=await import('./quest-dialogue-v34.mjs');const s=fresh();s.supplyQuest='complete';s.player.wood=1;s.player.ore=0;return questDialogue34(s,'what supplies do i need').includes('2 more wood and 2 more ore')&&questDialogue34(s,'how many quests remain')==='2 restoration quests remain.'&&questDialogue34(s,'give me gold')===null;}""")
  page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_contain_text('wood')
  page.locator('#quest-help-question').fill('what is my next restoration quest');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_have_text('Supply quest is next.')
  page.locator('#quest-help-question').fill('which quest comes next?');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_have_text('Supply quest is next.')
  page.locator('#quest-help-question').fill('what resources are missing?');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_contain_text('wood')
  page.locator('#quest-help-question').fill('what materials do i have?');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_contain_text('You carry')
  page.locator('#quest-help-question').fill('what is my quest progress?');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_contain_text('of 3 restoration quests complete.')
  page.locator('#quest-help-question').fill('what will the next quest cost?');page.locator('#quest-help').click();expect(page.locator('#quest-help-result')).to_have_text('The next quest requires 2 wood and 1 ore in total.')
  page.locator('#class-select').select_option('ranger');page.locator('#class-choose').click();expect(page.locator('#class-status')).to_have_text('Class: ranger');expect(page.locator('#class-choose')).to_be_disabled();expect(page.locator('#skills')).to_contain_text('woodcutting Lv');expect(page.locator('#skills')).to_contain_text('mining Lv')
  page.locator('#reset').click();page.locator('#class-select').select_option('necromancer');page.locator('#class-choose').click();expect(page.locator('#class-status')).to_have_text('Class: necromancer');expect(page.locator('#class-choose')).to_be_disabled()
  page.locator('#weapon-select').select_option('scythe');page.locator('#weapon-equip').click();expect(page.locator('#weapon-status')).to_have_text('Equipped: scythe');page.locator('#class-ability').click();expect(page.locator('#ability-status')).to_contain_text('Spectral skeleton active');page.locator('#director-ask').click();expect(page.locator('#director-result')).to_contain_text('Protect the grove')
  page.locator('#director-accept').click();expect(page.locator('#director-result')).to_have_text('Objective accepted.');expect(page.locator('#director-progress')).to_contain_text('0/3');page.locator('#director-claim').click();expect(page.locator('#director-result')).to_contain_text('Complete the objective')
  expect(page.locator('#profession-status')).to_contain_text('Raw fish 0');expect(page.locator('#skills')).to_contain_text('farming Lv');expect(page.locator('#skills')).to_contain_text('cooking Lv');expect(page.locator('#skills')).to_contain_text('fishing Lv')
  expect(page.locator('#skills')).to_contain_text('alchemy Lv');expect(page.locator('#skills')).to_contain_text('fletching Lv');page.locator('#reset').click();page.locator('#director-ask').click();expect(page.locator('#director-result')).to_contain_text('Protect the grove');expect(page.locator('#director-alternatives option')).to_have_count(3);page.locator('#director-decline').click();expect(page.locator('#director-episodes')).to_contain_text('declined:');expect(page.locator('#director-memory')).to_have_text('Learned quest outcomes: 1');page.reload();expect(page.locator('#director-episodes')).to_contain_text('declined:');expect(page.locator('#director-memory')).to_have_text('Learned quest outcomes: 1');page.locator('#director-ask').click();expect(page.locator('#director-result')).to_contain_text('Collect');page.locator('#director-clear-memory').click();expect(page.locator('#director-memory')).to_have_text('Learned quest outcomes: 0')
  expect(page.locator('#weapon-tier')).to_have_text('Refinement: 0 / 3');page.locator('#weapon-refine').click();expect(page.locator('#weapon-result')).to_contain_text('Refinement requires');expect(page.locator('#weapon-tier')).to_have_text('Refinement: 0 / 3')
  expect(page.locator('#explore-status')).to_have_text('0 / 3 landmarks discovered');page.locator('#explore').click();expect(page.locator('#explore-result')).to_contain_text('Approach');page.locator('[data-trade="arrows"]').click();expect(page.locator('#trade-result')).to_contain_text('enough in-game gold')
  expect(page.locator('#bounty-status')).to_contain_text('Pathfinder: 0/2');page.locator('#bounty-claim').click();expect(page.locator('#bounty-result')).to_contain_text('Complete the bounty')
  page.locator('#class-select').select_option('ranger');page.locator('#class-choose').click();expect(page.locator('#class-status')).to_have_text('Class: ranger')
  page.locator('#profile-save').click();expect(page.locator('#profile-result')).to_contain_text('saved')
  page.reload();page.locator('#profile-resume').click();expect(page.locator('#class-status')).to_have_text('Class: ranger');expect(page.locator('#profile-result')).to_contain_text('new expedition')
  expect(page.locator('#campaign-status')).to_contain_text('Protect the grove: In progress')
  page.locator('#campaign-claim').click();expect(page.locator('#campaign-result')).to_contain_text('Finish')
  page.locator('#camp-rest').click();expect(page.locator('#camp-result')).to_contain_text('Bring cooked fish')
  expect(page.locator('#relationship-status')).to_contain_text('Stranger')
  page.locator('[data-conversation="listen"]').click()
  expect(page.locator('#relationship-result')).not_to_be_empty()
  assert page.evaluate("""async()=>{const {fresh}=await import('./engine-v41.mjs');const {chooseConversation,relationship,saveRelationship,resumeRelationship}=await import('./relationship-v57.mjs');const s=fresh();s.player.x=s.npc.x;s.player.z=s.npc.z;chooseConversation(s,'listen');saveRelationship(s,localStorage,'test');const t=fresh();const ok=resumeRelationship(t,localStorage,'test')&&relationship(t).trust===1;localStorage.removeItem('ashgrove-relationship-v57:test');return ok;}""")
  page.locator('#mira-advice').click();expect(page.locator('#mira-advice-result')).not_to_be_empty()
  page.locator('[data-expedition-choice="scout"]').click();expect(page.locator('#expedition-choice-result')).not_to_be_empty()
  assert not errors,errors;assert not external,external
  b.close()
  print('ASHGROVE_V59_CHOICE_PASS synthetic gamepad input through real offline browser movement dialogue ranged attack')
finally:server.shutdown()
