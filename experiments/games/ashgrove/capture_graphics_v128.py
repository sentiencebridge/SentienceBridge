"""Capture real rendered game graphics, independently of combat outcome."""
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from functools import partial
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).parent
out=root/'graphics-v128';out.mkdir(exist_ok=True)
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args): pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(root/'dist')));Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  browser=pw.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  page=browser.new_page(viewport={'width':1200,'height':900},device_scale_factor=1)
  page.goto(f'http://127.0.0.1:{server.server_port}/index.html')
  expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  page.locator('#view canvas').wait_for()
  expect(page.locator('#view')).to_have_attribute('data-atmospheric-wisps','18')
  expect(page.locator('#view')).to_have_attribute('data-mist-batches','1')
  expect(page.locator('#threat-hud')).to_be_visible()
  expect(page.locator('#view')).to_have_attribute('data-threat','clear')
  expect(page.locator('#threat-meter')).to_be_hidden()
  expect(page.locator('#world-vitality')).to_be_visible()
  expect(page.locator('#world-mana')).to_be_visible()
  expect(page.locator('#attack-status')).to_be_visible()
  page.wait_for_function("document.querySelector('#attack-status').dataset.ready===document.querySelector('#view').dataset.attackReady")
  assert page.evaluate("Number(document.querySelector('#world-mana').value)===Number(document.querySelector('#view').dataset.playerMana)")
  assert page.evaluate("Number(document.querySelector('#world-vitality').value)===Number(document.querySelector('#view').dataset.playerHp)")
  page.wait_for_timeout(250)
  print('GROVE_RENDER_METRICS',page.locator('#view').get_attribute('data-draw-calls'),page.locator('#view').get_attribute('data-triangles'),flush=True)
  expect(page.locator('#view')).to_have_attribute('data-landmark-architecture','3')
  page.locator('#view').screenshot(path=str(out/'grove.png'))
  page.screenshot(path=str(out/'interface.png'))
  # Observe real movement and procedural gait, not a direct simulation mutation.
  page.keyboard.down('w')
  try:
   expect(page.locator('#view')).to_have_attribute('data-walking','true',timeout=10000)
   page.locator('#view').screenshot(path=str(out/'walking.png'))
  finally:page.keyboard.up('w')
  page.locator('#reset').click()
  expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  page.locator('#crypt').click()
  expect(page.locator('#crypt-map')).to_have_attribute('data-active','true')
  expect(page.locator('#view')).to_have_attribute('data-outdoor-visible','false',timeout=15000)
  expect(page.locator('#view')).to_have_attribute('data-landmark-architecture','0')
  print('CRYPT_RENDER_METRICS',page.locator('#view').get_attribute('data-draw-calls'),page.locator('#view').get_attribute('data-triangles'),flush=True)
  page.locator('#view').screenshot(path=str(out/'crypt.png'))
  # Wait for a nearby enemy to wind up during actual simulation; no state injection.
  page.keyboard.down('d')
  try:
   expect(page.locator('#view')).to_have_attribute('data-threat','danger',timeout=25000)
  finally:page.keyboard.up('d')
  expect(page.locator('#threat-meter')).to_be_visible(timeout=8000)
  page.locator('#view').screenshot(path=str(out/'danger.png'))
  page.wait_for_function("Number(document.querySelector('#view').dataset.playerHp)<100",timeout=30000)
  assert page.evaluate("Number(document.querySelector('#world-vitality').value)===Number(document.querySelector('#view').dataset.playerHp)")
  print('ASHGROVE_V128_LIVE_HEALTH_PASS',flush=True)
  print('ASHGROVE_V128_LIVE_DANGER_PASS',flush=True)
  page.locator('#exit-duel').click()
  expect(page.locator('#view')).to_have_attribute('data-threat','clear')
  expect(page.locator('#threat-meter')).to_be_hidden()
  page.locator('#boss').click()
  expect(page.locator('#boss-status')).to_contain_text('Thorn Warden')
  page.wait_for_timeout(300)
  expect(page.locator('#warden-hud')).to_be_visible()
  page.wait_for_function("Number(document.querySelector('#warden-health').value)===Number(document.querySelector('#view').dataset.bossHp)")
  page.locator('#view').screenshot(path=str(out/'warden.png'))
  print('ASHGROVE_V128_WARDEN_HUD_PASS',flush=True)
  expect(page.locator('#threat-hud')).to_be_visible()
  print('ASHGROVE_V128_THREAT_HUD_PASS',flush=True)
  print('ASHGROVE_GRAPHICS_V128 '+','.join(x.name for x in out.glob('*.png')),flush=True)
  mobile=browser.new_page(viewport={'width':390,'height':844},device_scale_factor=1,is_mobile=True,has_touch=True)
  mobile.goto(f'http://127.0.0.1:{server.server_port}/index.html')
  expect(mobile.locator('#boss')).to_be_enabled(timeout=45000)
  mobile.locator('#view canvas').wait_for()
  assert mobile.locator('#attack').bounding_box()['height']>=48
  assert mobile.locator('[data-move=up]').bounding_box()['height']>=48
  assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth+1')
  mobile.screenshot(path=str(out/'mobile.png'))
  print('ASHGROVE_V128_MOBILE_TOUCH_LAYOUT_PASS',flush=True)
  browser.close()
finally:server.shutdown()
