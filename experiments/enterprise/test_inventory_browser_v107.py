from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
import json
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(Path(__file__).parent)));Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  b=p.chromium.launch();page=b.new_page();page.goto(f'http://127.0.0.1:{server.server_port}/inventory-v107.html');page.locator('#scan-mode').select_option('gtin')
  page.locator('#scan-product').fill('036000291452');page.locator('#scan-serial').fill('0007');page.locator('#scan-location').fill('A');page.locator('#scan-add').click()
  expect(page.locator('#scan-status')).to_have_text('Count added; verify again.')
  assert '00036000291452,0007,A' in json.loads(page.locator('#first').input_value())[0]
  page.locator('#scan-product').fill('00036000291452');page.locator('#scan-serial').fill('0007');page.locator('#scan-location').fill('B');page.locator('#scan-add').click()
  expect(page.locator('#scan-status')).to_contain_text('duplicate flagged');expect(page.locator('#export')).to_be_disabled()
  old=page.locator('#first').input_value();page.locator('#scan-product').fill('036000291453');page.locator('#scan-serial').fill('0008');page.locator('#scan-add').click();expect(page.locator('#scan-status')).to_contain_text('rejected');assert old==page.locator('#first').input_value()
  b.close()
finally:server.shutdown()
