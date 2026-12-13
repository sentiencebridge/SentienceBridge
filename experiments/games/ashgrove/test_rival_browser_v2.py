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
  page.goto(f'http://127.0.0.1:{server.server_port}/experiments/games/ashgrove/v2.html')
  expect(page.locator('#duel')).to_be_enabled(timeout=30000)
  parity=page.evaluate("""async()=>{const f=await (await fetch('./rival-fixture.json')).json(),s=await ort.InferenceSession.create('./rival.onnx',{executionProviders:['wasm']});let n=0;for(const r of f){const o=await s.run({observation:new ort.Tensor('float32',Float32Array.from(r.x),[1,6])});const a=Array.from(o.logits.data);n+=Number(a.indexOf(Math.max(...a))===r.expected);}await s.release();return [n,f.length]}""")
  assert parity==[100,100],parity
  page.locator('#duel').click();expect(page.locator('#neural')).to_contain_text('Neural decision',timeout=10000)
  expect(page.locator('#status')).to_contain_text('Undead remaining: 1')
  page.locator('[data-style=range]').click();page.locator('#attack').click();expect(page.locator('#skills')).to_contain_text('range Lv 1 (6 XP)')
  assert not errors,errors;assert not external,external
  page.screenshot(path='/tmp/ashgrove-v2.png',full_page=True);b.close()
  print('ASHGROVE_V2_BROWSER_PASS 100/100 ONNX parity neural rival decisions and ranged combat')
finally:server.shutdown()
