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
  page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
  expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  page.evaluate("()=>navigator.serviceWorker.ready");page.wait_for_function("navigator.serviceWorker.controller!==null",timeout=45000)
  ctx.set_offline(True);page.reload();expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  page.locator('#mira-reflect').click();expect(page.locator('#mira-reflection-result')).to_contain_text('Approach Mira')
  page.locator('#mira-free-question').fill('remember our memories');page.locator('#mira-free-ask').click();expect(page.locator('#mira-free-result')).to_contain_text('Approach her')
  page.locator('#class-select').select_option('guardian');page.locator('#class-choose').click()
  page.locator('[data-talent="0"]').click();expect(page.locator('[data-talent="0"]')).to_contain_text('learned')
  expect(page.locator('[data-talent="1"]')).to_be_disabled()
  page.locator('#crypt').click();expect(page.locator('#crypt-status')).to_contain_text('5 enemies remain')
  expect(page.locator('#crypt-map')).to_contain_text('Lantern Hall')
  expect(page.locator('#crypt-map')).to_have_attribute('data-active','true')
  expect(page.locator('#route-hint')).to_be_enabled();page.locator('#route-hint').click();expect(page.locator('#route-hint-result')).to_contain_text('tiles to Warden Sanctum');expect(page.locator('#route-hint-result')).to_contain_text('next step');page.locator('#guide-destination').select_option('Echo Gallery');page.locator('#route-hint').click();expect(page.locator('#route-hint-result')).to_contain_text('Echo Gallery');assert page.locator('#route-hint-result').get_attribute('data-direction') in ('north','south','east','west')
  page.wait_for_function("Number(document.querySelector('#crypt-navigation').dataset.steps)>0",timeout=15000)
  page.locator('#exit-duel').click();expect(page.locator('[data-talent="0"]')).to_contain_text('learned')
  expect(page.locator('#crypt-map')).to_have_text('The grove');expect(page.locator('#route-hint')).to_be_disabled()
  page.locator('#sound').click();expect(page.locator('#sound')).to_have_attribute('aria-pressed','true')
  page.locator('[data-style=magic]').click();page.locator('#aim').select_option('east');page.locator('#element').select_option('frost');page.locator('#boss').click()
  expect(page.locator('#boss-status')).to_contain_text('Thorn Warden')
  expect(page.locator('#warden-hud')).to_be_visible()
  page.wait_for_function("Number(document.querySelector('#warden-health').value)===Number(document.querySelector('#view').dataset.bossHp)")
  boss_hp=float(page.locator('#warden-health').get_attribute('value'))
  assert float(page.locator('#warden-health').get_attribute('max'))>=boss_hp>0
  expect(page.locator('#warden-hud')).to_have_attribute('data-phase','1')
  page.locator('#surge').click();expect(page.locator('#combat-feedback')).to_contain_text('Surge')
  page.wait_for_function("Number(document.querySelector('#view').dataset.playerMana)<50 && Number(document.querySelector('#world-mana').value)===Number(document.querySelector('#view').dataset.playerMana)",timeout=15000)
  print('ASHGROVE_V133_LIVE_MANA_PASS',flush=True)
  page.wait_for_function("(hp)=>Number(document.querySelector('#warden-health').value)<hp && Number(document.querySelector('#warden-health').value)===Number(document.querySelector('#view').dataset.bossHp)",arg=boss_hp,timeout=15000)
  print('ASHGROVE_V133_LIVE_WARDEN_DAMAGE_PASS',flush=True)
  page.wait_for_function("()=>{const p=document.querySelector('#warden-health'),h=document.querySelector('#warden-hud');return Number(h.dataset.phase)===(p.value<=p.max/2?2:1)}")
  expect(page.locator('#combat-feedback')).to_have_attribute('data-hits','3')
  expect(page.locator('#combat-feedback')).to_have_attribute('data-element','frost')
  expect(page.locator('#impact-banner')).to_have_attribute('data-element','frost');assert int(page.locator('#impact-banner').get_attribute('data-damage'))>0
  expect(page.locator('#sound')).to_have_attribute('data-tones','1')
  frost=page.locator('#prime-ember')
  expect(frost).to_be_enabled()
  expect(frost).to_contain_text('Switch to Ember')
  assert 0<float(page.locator('#frost-time').get_attribute('value'))<=4
  before=page.locator('#combat-feedback').get_attribute('data-strikes')
  page.locator('#aim').select_option('auto');frost.tap()
  expect(page.locator('#element')).to_have_value('ember')
  expect(frost).to_be_disabled()
  expect(page.locator('#combat-feedback')).to_have_attribute('data-strikes',before)
  print('ASHGROVE_V133_MARK_SWITCH_PASS',flush=True)
  first=int(page.locator('#combat-feedback').get_attribute('data-strikes'))
  # Simulation cooldown, not wall time: software rendering can be substantially slower.
  import json
  first_request=json.loads(page.locator('#view').get_attribute('data-last-attack-request'))
  assert first_request['accepted'],first_request
  page.wait_for_function("document.querySelector('#attack-status').dataset.ready===document.querySelector('#view').dataset.attackReady")
  # Require fresh simulation time after the first attack, not a stale pre-strike DOM flag.
  page.wait_for_function("(t)=>{const d=document.querySelector('#view').dataset;return Number(d.simTime)>t && d.attackReady==='true'}",arg=first_request['time']+0.05,timeout=30000)
  expect(page.locator('#attack-status')).to_have_text('Attack ready')
  page.locator('#surge').click()
  request=json.loads(page.locator('#view').get_attribute('data-last-attack-request'));print('V116_ATTACK_REQUEST',request,flush=True);assert request['accepted'],request
  page.wait_for_function("(n)=>Number(document.querySelector('#combat-feedback').dataset.strikes)>n",arg=first,timeout=10000)
  print('V116_COMBO_FEEDBACK',page.locator('#combat-feedback').inner_text(),flush=True)
  expect(page.locator('#combat-feedback')).to_contain_text('THERMAL SHATTER',timeout=10000)
  expect(page.locator('#combat-feedback')).to_have_attribute('data-element','ember')
  expect(page.locator('#impact-banner')).to_have_attribute('data-combo','true');expect(page.locator('#impact-banner')).to_contain_text('THERMAL SHATTER')
  expect(page.locator('#rarity')).to_contain_text('Common staff')
  page.locator('#sound').click();expect(page.locator('#sound')).to_have_attribute('aria-pressed','false')
  expect(page.locator('#neural')).to_contain_text('Thorn Warden reading',timeout=15000)
  page.locator('#exit-duel').click();expect(page.locator('#status')).to_contain_text('Undead remaining: 6')
  expect(page.locator('#skills')).to_contain_text('magic Lv 1 (0 XP)')
  expect(page.locator('#boss-status')).to_have_text('No boss trial active')
  expect(page.locator('#prime-ember')).to_be_hidden()
  expect(page.locator('#impact-banner')).to_have_attribute('data-active','false')
  print('ASHGROVE_V133_CLEAR_PASS',flush=True)
  expect(page.locator('#warden-hud')).to_be_hidden()
  page.wait_for_function("Number(document.querySelector('#world-mana').value)===50",timeout=10000)
  print('ASHGROVE_V133_RESTORED_MANA_PASS',flush=True)
  expect(page.locator('#checkpoint-status')).to_have_attribute('data-available','false');expect(page.locator('#profile-resume')).to_be_disabled()
  page.locator('#profile-save').click();expect(page.locator('#profile-result')).to_contain_text('saved on this device')
  page.reload();expect(page.locator('#boss')).to_be_enabled(timeout=45000);expect(page.locator('#warden-hud')).to_be_hidden()
  expect(page.locator('#checkpoint-status')).to_have_attribute('data-available','true');expect(page.locator('#profile-resume')).to_be_enabled()
  page.locator('#profile-resume').click();expect(page.locator('#profile-result')).to_contain_text('resumed');expect(page.locator('[data-talent="0"]')).to_contain_text('learned')
  print('ASHGROVE_V133_OFFLINE_RELOAD_PASS',flush=True)
  assert not errors,errors;assert not external,external
  b.close()
  print('ASHGROVE_V116_COMBAT_PASS offline mobile browser, directional frost surge, ember combo, WebAudio activation, real ONNX boss decisions, arena restoration')
finally:server.shutdown()
