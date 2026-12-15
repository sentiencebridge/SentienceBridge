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
  def approach():
   page.locator('#walk-mira').click()
   expect(page.locator('#mira-range')).to_have_text('Mira is within speaking distance.',timeout=30000)
  def ask(q,expected):
   page.locator('#mira-free-question').fill(q);page.locator('#mira-free-ask').click()
   expect(page.locator('#mira-free-result')).to_contain_text(expected)
  expect(page.locator('#garden-result')).to_contain_text('Golden-angle garden: 55')
  page.locator('#garden-pattern').select_option('radial');expect(page.locator('#garden-result')).to_contain_text('Radial garden: 55')
  approach()
  ask('heard your words','do not remember')
  page.locator('[data-conversation="listen"]').click()
  expect(page.locator('#relationship-status')).to_contain_text('Trust 1')
  ask('heard your words','you listened to me')
  expect(page.locator('#mira-memory-source')).to_contain_text('conversation #1 (listen)')
  ask('shared food','do not remember')
  expect(page.locator('#relationship-status')).to_contain_text('Trust 1')
  ask('heard your words','you listened to me')
  expect(page.locator('#mira-memory-source')).to_contain_text('conversation #1 (listen)')
  ask('shared food','do not remember')
  expect(page.locator('#mira-memory-source')).to_have_text('')
  page.locator('#profile-save').click();expect(page.locator('#profile-result')).to_contain_text('Character and Mira memories saved')
  page.reload();expect(page.locator('#boss')).to_be_enabled(timeout=45000)
  expect(page.locator('#relationship-status')).to_contain_text('Trust 0')
  page.locator('#profile-resume').click();expect(page.locator('#profile-result')).to_contain_text('Character and Mira memories resumed')
  expect(page.locator('#relationship-status')).to_contain_text('Trust 1')
  approach();ask('heard your words','you listened to me')
  expect(page.locator('#mira-memory-source')).to_contain_text('conversation #1 (listen)')
  page.locator('[data-conversation="listen"]').click()
  expect(page.locator('#relationship-status')).to_contain_text('Trust 1')
  page.locator('#reset').click();expect(page.locator('#relationship-status')).to_contain_text('Trust 0')
  expect(page.locator('#mira-memory-source')).to_have_text('')
  approach();ask('heard your words','do not remember')
  assert not errors,errors;assert not external,external
  b.close()
  print('ASHGROVE_V108_GARDEN_EPISODE_PASS offline actual walking, positive recall, missing recall, evidence, reload, duplicate refusal and reset isolation')
finally:server.shutdown()
