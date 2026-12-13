from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright,expect
import os
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Quiet);Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  page=b.new_page(viewport={'width':390,'height':844},device_scale_factor=1,has_touch=True)
  errors=[];external=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.goto(f'http://127.0.0.1:{server.server_port}/experiments/games/ashgrove/index.html')
  expect(page.locator('canvas')).to_be_visible();expect(page.locator('#stats')).to_contain_text('HP');expect(page.locator('#status')).to_contain_text('Undead remaining')
  assert page.locator('canvas').evaluate("c=>!!c.getContext('webgl2')")
  page.locator('[data-style=magic]').click();expect(page.locator('[data-style=magic]')).to_have_attribute('aria-pressed','true')
  page.keyboard.down('w');page.wait_for_timeout(550);page.keyboard.up('w')
  page.locator('#interact').click();expect(page.locator('#status')).to_contain_text('active')
  page.locator('#reset').click();expect(page.locator('#status')).to_contain_text('unstarted')
  expect(page.locator('[data-style=melee]')).to_have_attribute('aria-pressed','true')
  assert not errors,errors;assert not external,external
  page.screenshot(path='/tmp/ashgrove-v1.png',full_page=True);b.close()
  print('ASHGROVE_V1_BROWSER_PASS actual WebGL2 mobile viewport quest style reset zero external requests')
finally:server.shutdown()
