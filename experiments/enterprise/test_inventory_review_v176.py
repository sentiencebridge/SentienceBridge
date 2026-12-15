from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parent
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root)))
Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  b=p.chromium.launch();page=b.new_page(accept_downloads=True);external=[];errors=[]
  page.on('request',lambda r:external.append(r.url) if not r.url.startswith('http://127.0.0.1:') else None)
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(f'http://127.0.0.1:{server.server_port}/inventory-review-v176.html')
  page.locator('#file').set_input_files({'name':'synthetic.csv','mimeType':'text/csv','buffer':b'product,serial,location\nTEST,001,A\nTEST,001,B\nTEST,002,A\n'})
  expect(page.locator('#status')).to_contain_text('File loaded locally')
  page.locator('#review').click();expect(page.locator('#status')).to_contain_text('3 source records; 2 flagged rows')
  expect(page.locator('#results tr')).to_have_count(2)
  with page.expect_download() as event:page.locator('#download').click()
  assert 'location conflict' in event.value.path().read_text()
  page.locator('#source').fill('product,serial,location\nTEST,001,A\n')
  expect(page.locator('#download')).to_be_disabled();expect(page.locator('#results tr')).to_have_count(0)
  page.locator('#review').click();expect(page.locator('#status')).to_contain_text('0 flagged rows')
  assert not errors,errors;assert not external,external;b.close()
  print('INVENTORY_V176_BROWSER_PASS local synthetic import, conflict review, export, stale review invalidation')
finally:server.shutdown()
