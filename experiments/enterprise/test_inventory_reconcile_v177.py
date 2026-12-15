from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright,expect
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(Path(__file__).resolve().parent)))
Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  b=p.chromium.launch();page=b.new_page(accept_downloads=True);external=[];errors=[]
  page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None);page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(f'http://127.0.0.1:{server.server_port}/inventory-reconcile-v177.html')
  page.locator('#review').click();expect(page.locator('#results tr')).to_have_count(3)
  expect(page.locator('#status')).to_contain_text('3 discrepancies')
  with page.expect_download() as e:page.locator('#download').click()
  assert 'missing count' in e.value.path().read_text()
  page.locator('#counted').fill(page.locator('#expected').input_value());expect(page.locator('#download')).to_be_disabled();page.locator('#review').click();expect(page.locator('#results tr')).to_have_count(0)
  page.locator('#expected').fill('bad');expect(page.locator('#download')).to_be_disabled()
  assert not external and not errors,(external,errors);b.close()
  print('INVENTORY_V177_BROWSER_PASS expected-counted comparison, export and invalidation')
finally:server.shutdown()
