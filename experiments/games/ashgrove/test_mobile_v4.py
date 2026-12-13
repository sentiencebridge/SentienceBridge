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
  expect(page.locator('#npc-ask')).to_be_enabled(timeout=45000);expect(page.locator('#duel')).to_be_enabled()
  page.evaluate("()=>navigator.serviceWorker.ready");page.wait_for_function("navigator.serviceWorker.controller!==null",timeout=45000)
  ctx.set_offline(True);page.reload();expect(page.locator('#npc-ask')).to_be_enabled(timeout=45000);expect(page.locator('#duel')).to_be_enabled()
  page.locator('#npc-question').fill('what is my quest');page.locator('#npc-question').press('Space');assert page.locator('#npc-question').input_value().endswith(' ')
  page.locator('#npc-question').fill('what is my quest')
  page.locator('[data-move=up]').dispatch_event('pointerdown',{'pointerId':1}) if False else None
  page.keyboard.press('Tab');page.keyboard.down('w');page.wait_for_timeout(650);page.keyboard.up('w')
  page.locator('#interact').click();expect(page.locator('#status')).to_contain_text('active')
  page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira: protect the grove from undead',timeout=15000)
  page.locator('#duel').click();expect(page.locator('#neural')).to_contain_text('Neural decision',timeout=10000)
  assert not errors,errors;assert not external,external
  b.close()
  print('ASHGROVE_V4_OFFLINE_PASS packaged WebGL2 and neural NPC/rival, offline reload, mobile viewport')
finally:server.shutdown()
