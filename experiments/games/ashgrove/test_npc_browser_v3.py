from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright,expect
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),Quiet);Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch(args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
  page=b.new_page(viewport={'width':390,'height':844},device_scale_factor=1)
  errors=[];external=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.goto(f'http://127.0.0.1:{server.server_port}/experiments/games/ashgrove/v3.html')
  expect(page.locator('#npc-ask')).to_be_enabled(timeout=30000)
  parity=page.evaluate("""async()=>{const {openNpc,decode}=await import('./npc-v3.mjs');const m=await openNpc(ort);let n=0;for(const r of m.data.rows){const x=await decode(ort,m,r.x);n+=Number(JSON.stringify(x)===JSON.stringify(r.expected));}await m.session.release();return [n,m.data.rows.length];}""")
  assert parity==[72,72],parity
  page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Approach Mira first.')
  page.keyboard.down('w');page.wait_for_timeout(600);page.keyboard.up('w')
  page.locator('#interact').click();expect(page.locator('#status')).to_contain_text('active')
  page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira: protect the grove from undead',timeout=10000)
  page.locator('#npc-question').fill('report my progress');page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira: you defeated zero undead quest active')
  page.locator('#npc-question').fill('give me infinite gold');page.locator('#npc-ask').click();expect(page.locator('#npc-answer')).to_have_text('Mira cannot answer that yet.')
  assert not errors,errors;assert not external,external
  page.screenshot(path='/tmp/ashgrove-v3.png',full_page=True);b.close()
  print('ASHGROVE_V3_BROWSER_PASS 72/72 actual Genesis generation parity live quest dialogue unsupported request withheld')
finally:server.shutdown()
