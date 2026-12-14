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
  page.locator('[data-style=magic]').click();page.locator('#boss').click()
  expect(page.locator('#boss-status')).to_contain_text('Thorn Warden')
  page.locator('#surge').click();expect(page.locator('#combat-feedback')).to_contain_text('Surge')
  expect(page.locator('#combat-feedback')).to_have_attribute('data-hits','3')
  expect(page.locator('#neural')).to_contain_text('Thorn Warden reading',timeout=15000)
  page.locator('#exit-duel').click();expect(page.locator('#status')).to_contain_text('Undead remaining: 6')
  expect(page.locator('#skills')).to_contain_text('magic Lv 1 (0 XP)')
  expect(page.locator('#boss-status')).to_have_text('No boss trial active')
  assert not errors,errors;assert not external,external
  b.close()
  print('ASHGROVE_V69_COMBAT_PASS offline mobile browser, three-target surge, real ONNX boss decisions, arena restoration')
finally:server.shutdown()
