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
  page.goto(f'http://127.0.0.1:{server.server_port}/athena-browser-v201.html')
  expect(page.locator('#send')).to_be_disabled()
  page.evaluate("""async()=>{const {mountDeviceAthena}=await import('./athena-browser-v201.mjs');let cb;window.counts={calls:0,spoken:0};window.revoke=()=>cb('SIGNED_OUT',null);class R{static async available(){return 'available'}constructor(){this.processLocally=false}start(){window.rec=this}abort(){}}class U{constructor(text){this.text=text}}Object.defineProperty(window,'SpeechRecognition',{value:R,configurable:true});Object.defineProperty(window,'SpeechSynthesisUtterance',{value:U,configurable:true});Object.defineProperty(window,'speechSynthesis',{value:{cancel(){},getVoices:()=>[{localService:true,lang:'en-US'}],speak:()=>counts.spoken++},configurable:true});window.session=await mountDeviceAthena({client:{auth:{getUser:async()=>({data:{user:{id:'fixture-owner',email_confirmed_at:'yes'}}}),onAuthStateChange:f=>{cb=f;return {data:{subscription:{unsubscribe(){}}}}}},functions:{invoke:async()=>{counts.calls++;return {data:{answer:'Synthetic browser reply'}}}}},ownerId:'fixture-owner',document,window})}""")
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
  page.evaluate("()=>revoke()")
  expect(page.locator('#send')).to_be_disabled();expect(page.locator('#answer')).to_have_text('')
  assert page.evaluate('counts.calls')==2
  assert not errors,errors
  assert not external,external
  b.close()
  print('ATHENA_V201_CHROMIUM_UI_PASS simulated owner, local speech, review, explicit local playback, revocation; no external requests')
finally:server.shutdown()
