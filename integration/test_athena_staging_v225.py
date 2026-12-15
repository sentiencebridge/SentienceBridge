"""Real Chromium UI; simulated identity, server and speech. No production requests."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect
root=Path(__file__).resolve().parent
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root)))
Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch()
  page=b.new_page(viewport={'width':390,'height':844})
  errors=[];external=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  expect(page.locator('#send')).to_be_disabled()
  page.evaluate("""async()=>{let cb;window.counts={calls:0,spoken:0};window.revoke=()=>cb('SIGNED_OUT',null);class R{static async available(){return 'available'}constructor(){this.processLocally=false}start(){window.rec=this}abort(){}}class U{constructor(text){this.text=text}}Object.defineProperty(window,'SpeechRecognition',{value:R,configurable:true});Object.defineProperty(window,'SpeechSynthesisUtterance',{value:U,configurable:true});Object.defineProperty(window,'speechSynthesis',{value:{cancel(){},getVoices:()=>[{localService:true,lang:'en-US'}],speak:()=>counts.spoken++},configurable:true});window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{client:{auth:{getUser:async()=>({data:{user:{id:'fixture-owner',email_confirmed_at:'yes'}}}),onAuthStateChange:f=>{cb=f;return {data:{subscription:{unsubscribe(){}}}}}},functions:{invoke:async()=>{counts.calls++;return {data:{answer:'Synthetic browser reply'}}}}},ownerId:'fixture-owner'}}))}""")
  expect(page.locator('#send')).to_be_enabled()
  page.locator('#probe-device').click()
  expect(page.locator('#device-result')).to_contain_text('On-device recognition available')
  assert page.evaluate('!window.rec')
  page.locator('#listen').click()
  page.wait_for_function("!!window.rec")
  page.evaluate("()=>rec.onresult({results:[Object.assign([{transcript:'hello Athena'}],{isFinal:true})]})")
  expect(page.locator('#draft')).to_have_value('hello Athena')
  assert page.evaluate('counts.calls')==0
  page.locator('#send').click()
  expect(page.locator('#answer')).to_have_text('Synthetic browser reply')
  assert page.evaluate('counts.spoken')==0
  page.locator('#speak').click();assert page.evaluate('counts.spoken')==1
  expect(page.locator('#draft')).to_have_value('')
  page.locator('#draft').fill('second turn')
  page.locator('#send').click()
  expect(page.locator('#answer')).to_have_text('Synthetic browser reply')
  expect(page.locator('#draft')).to_have_value('')
  page.evaluate("""()=>{SpeechRecognition.available=()=>new Promise(resolve=>window.completeProbe=resolve)}""")
  page.locator('#probe-device').click()
  page.wait_for_function("typeof window.completeProbe==='function'")
  page.evaluate("()=>{revoke();completeProbe('available')}")
  for control in ['#send','#draft','#listen','#speak','#probe-device']:expect(page.locator(control)).to_be_disabled()
  for control in ['#capabilities','#device-result','#answer']:expect(page.locator(control)).to_have_text('')
  print('ATHENA_V225_REVOKED_PROBE_PASS',flush=True)
  expect(page.locator('#send')).to_be_disabled();expect(page.locator('#answer')).to_have_text('')
  assert page.evaluate('counts.calls')==2
  opening=b.new_page()
  opening.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  opening.evaluate("""()=>{window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{
    getUser:()=>new Promise(resolve=>window.completeIdentity=resolve),
    onAuthStateChange:()=>({data:{subscription:{unsubscribe(){}}}})},
    functions:{invoke:async()=>{throw Error('no invocation expected')}}}}}))}""")
  opening.wait_for_function("typeof completeIdentity==='function'")
  opening.evaluate("""async()=>{window.dispatchEvent(new Event('pagehide'));completeIdentity({data:{user:{id:'fixture-owner',email_confirmed_at:'yes'}}});await new Promise(r=>setTimeout(r,0))}""")
  expect(opening.locator('#status')).to_have_text('Session closed')
  for control in ['#send','#draft','#listen','#speak','#probe-device']:expect(opening.locator(control)).to_be_disabled()
  opening.close()
  print('ATHENA_V225_PAGEHIDE_DURING_SIGNIN_PASS',flush=True)
  # A pending reply must not survive an owner sign-out.
  race=b.new_page()
  race.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  race.evaluate("""()=>{let cb;window.calls=0;window.revoke=()=>cb('SIGNED_OUT',null);window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{getUser:async()=>({data:{user:{id:'fixture-owner',email_confirmed_at:'yes'}}}),onAuthStateChange:f=>{cb=f;return {data:{subscription:{unsubscribe(){}}}}}},functions:{invoke:async()=>{window.calls++;return new Promise(resolve=>window.finish=()=>resolve({data:{answer:'late reply'}}))}}}}}))}""")
  expect(race.locator('#send')).to_be_enabled()
  race.locator('#draft').fill('pending synthetic turn');race.locator('#send').click()
  race.wait_for_function("window.calls===1 && typeof window.finish==='function'")
  race.evaluate("()=>{revoke();finish()}")
  expect(race.locator('#send')).to_be_disabled();expect(race.locator('#answer')).to_have_text('')
  race.wait_for_timeout(250);expect(race.locator('#answer')).to_have_text('')
  race.close()
  # Denied identity lookup must not initiate transport.
  denied=b.new_page()
  denied.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  denied.evaluate("""()=>{window.calls=0;window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{getUser:async()=>({error:{message:'fixture denied'}}),onAuthStateChange:f=>({data:{subscription:{unsubscribe(){}}}})},functions:{invoke:async()=>{window.calls++;return {data:{answer:'unexpected'}}}}}}}))}""")
  expect(denied.locator('#send')).to_be_disabled()
  expect(denied.locator('#draft')).to_be_disabled()
  expect(denied.locator('#status')).to_have_text('Session closed')
  assert denied.evaluate('window.calls')==0
  denied.close()
  # Reject an absent identity in a successful-shaped authentication response.
  missing=b.new_page()
  missing.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  missing.evaluate("""()=>{window.calls=0;window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{getUser:async()=>({data:{user:null}}),onAuthStateChange:f=>({data:{subscription:{unsubscribe(){}}}})},functions:{invoke:async()=>{window.calls++;return {data:{answer:'unexpected'}}}}}}}))}""")
  expect(missing.locator('#status')).to_have_text('Session closed')
  expect(missing.locator('#send')).to_be_disabled();expect(missing.locator('#draft')).to_be_disabled()
  assert missing.evaluate('window.calls')==0
  missing.close()
  # A missing authenticated host must never unlock a typed or speech control.
  nohost=b.new_page()
  nohost.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  nohost.evaluate("""()=>window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:null}}))""")
  expect(nohost.locator('#status')).to_contain_text('Authenticated staging host required')
  for control in ['#send','#draft','#listen','#speak','#probe-device']:expect(nohost.locator(control)).to_be_disabled()
  nohost.close()
  # Separate contexts: explicit non-owner or unverified email must remain locked.
  for user in [None,{}, {'id':False,'email_confirmed_at':'yes'}, {'id':0,'email_confirmed_at':'yes'}, {'id':'fixture-owner','email_confirmed_at':True}, {'id':['fixture-owner'],'email_confirmed_at':'yes'}, {'id':{'value':'fixture-owner'},'email_confirmed_at':'yes'}, {'id':' fixture-owner','email_confirmed_at':'yes'}, {'id':'fixture-owner','email_confirmed_at':[]}, {'id':'fixture-owner','email_confirmed_at':{}}, {'id':'fixture-owner','email_confirmed_at':42}, {'id':'fixture-owner','email_confirmed_at':'   '}, {'id':'fixture-owner','email_confirmed_at':'\t\n'}, {'id':'fixture-owner','email_confirmed_at':False}, {'id':'fixture-owner','email_confirmed_at':[]}, {'id':'fixture-owner','email_confirmed_at':{'value':'yes'}}, {'id':'fixture-owner','email_confirmed_at':0}, {'id':'fixture-owner\u0000','email_confirmed_at':'yes'}, {'id':'fixture-owner\n','email_confirmed_at':'yes'}, {'id':'fixture-other','user':{'id':'fixture-owner'},'email_confirmed_at':'yes'}, {'id':'fixture-other','app_metadata':{'role':'owner'},'email_confirmed_at':'yes'}, {'id':'fixture-other','email_confirmed_at':True}, {'id':'fixture-other','email_confirmed_at':{'value':'yes'}}, {'id':'fixture-owner\u200b','email_confirmed_at':'yes'}, {'id':'fixture-ownеr','email_confirmed_at':'yes'}, {'id':' fixture-owner','email_confirmed_at':'yes'}, {'id':'fixture-owner\t','email_confirmed_at':'yes'}, {'id':'Fixture-owner','email_confirmed_at':'yes'}, {'id':{'value':'fixture-owner'},'email_confirmed_at':'yes'}, {'id':123,'email_confirmed_at':'yes'}, {'id':['fixture-owner'],'email_confirmed_at':'yes'}, {'id':'fixture-owner ','email_confirmed_at':'yes'},{'id':'fixture-owner'},{'id':'fixture-other','email_confirmed_at':'yes'},{'id':'fixture-owner','email_confirmed_at':None},{'id':'fixture-owner','email_confirmed_at':''},{'id':'fixture-other','email_confirmed_at':None}]:
   other=b.new_page()
   other.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
   other.evaluate("""user=>{window.count=0;window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{getUser:async()=>({data:{user}}),onAuthStateChange:f=>({data:{subscription:{unsubscribe(){}}}})},functions:{invoke:async()=>{window.count++;return {data:{answer:'unexpected'}}}}}}}))}""",user)
   expect(other.locator('#status')).to_have_text('Session closed')
   expect(other.locator('#send')).to_be_disabled();expect(other.locator('#draft')).to_be_disabled()
   assert other.evaluate('window.count')==0
   other.close()
  # The user can lose authorization during a pending reply, even without an explicit sign-out event.
  switched=b.new_page()
  switched.goto(f'http://127.0.0.1:{server.server_port}/athena-staging-v225.html')
  switched.evaluate("""()=>{let cb;window.calls=0;window.switchIdentity=()=>cb('TOKEN_REFRESHED',{user:{id:'fixture-other'}});window.dispatchEvent(new CustomEvent('athena-host-ready',{detail:{ownerId:'fixture-owner',client:{auth:{getUser:async()=>({data:{user:{id:'fixture-owner',email_confirmed_at:'yes'}}}),onAuthStateChange:f=>{cb=f;return {data:{subscription:{unsubscribe(){}}}}}},functions:{invoke:async()=>{window.calls++;return new Promise(resolve=>window.finish=()=>resolve({data:{answer:'late reply'}}))}}}}}))}""")
  expect(switched.locator('#send')).to_be_enabled()
  switched.locator('#draft').fill('pending identity change');switched.locator('#send').click()
  switched.wait_for_function("window.calls===1 && typeof window.finish==='function'")
  switched.evaluate("()=>{switchIdentity();finish()}")
  expect(switched.locator('#send')).to_be_disabled()
  expect(switched.locator('#answer')).to_have_text('')
  switched.close()
  assert not errors,errors
  assert not external,external
  b.close()
  print('ATHENA_V225_STAGING_UI_PASS simulated owner, local speech, review, explicit local playback, revocation and pending response discard; no external requests')
finally:server.shutdown()