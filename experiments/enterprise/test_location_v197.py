"""Offline, synthetic location review on a narrow touch viewport."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect

server = ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(Path(__file__).parent)))
Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as pw:
  b=pw.chromium.launch()
  page=b.new_page(viewport={'width':390,'height':844},has_touch=True)
  errors=[]
  page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(f'http://127.0.0.1:{server.server_port}/inventory-reconcile-v197.html')
  page.context.set_offline(True)
  expect(page.locator('#find')).to_be_disabled()
  page.locator('#review').tap()
  page.locator('#location').fill('A01')
  page.locator('#location').press('Enter')
  expect(page.locator('#recount-list li')).to_have_count(1)
  expect(page.locator('#recount-list')).to_contain_text('001 · expected here')
  page.locator('#location').fill('C01')
  page.locator('#find').tap()
  expect(page.locator('#recount-list li')).to_have_count(2)
  expect(page.locator('#results tr')).to_have_count(3)
  page.locator('#counted').fill('')
  expect(page.locator('#find')).to_be_disabled()
  expect(page.locator('#download')).to_be_disabled()
  expect(page.locator('#recount-list li')).to_have_count(0)
  assert not errors,errors
  b.close()
  print('V197_OFFLINE_LOCATION_RECOUNT_PASS')
finally:
 server.shutdown()
