import functools,http.server,threading
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(Path(__file__).parent)));threading.Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  b=p.chromium.launch();page=b.new_page(viewport={'width':390,'height':844});page.goto(f'http://127.0.0.1:{server.server_port}/v74.html');page.locator('#feedback-next').click();expect(page.locator('#feedback-result')).to_have_text('Finish the current puzzle first.')
  route=page.evaluate("async()=>{const {newGame}=await import('./engine.mjs');const {solve}=await import('./solver-v2.mjs');return solve(newGame(17))}")
  for d in route:page.locator(f'[data-dir="{d}"]').click()
  expect(page.locator('#status')).to_contain_text('Garden restored!')
  page.locator('#feedback').select_option('too_easy');page.locator('#band').select_option('standard');page.locator('#feedback-next').click();expect(page.locator('#feedback-result')).to_contain_text('Suggested hard world');expect(page.locator('#status')).to_contain_text('Garden restored!')
  page.locator('#reset').click();expect(page.locator('#status')).to_contain_text('0/3 seeds recovered');b.close()
finally:server.shutdown()
