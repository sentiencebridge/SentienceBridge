from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from functools import partial
from threading import Thread
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
import json
root=Path(__file__).parent
server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root)));Thread(target=server.serve_forever,daemon=True).start()
try:
 with sync_playwright() as p:
  b=p.chromium.launch();page=b.new_page();base=f'http://127.0.0.1:{server.server_port}/';errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto(base+'inventory-v78.html')
  h='product,serial,location\n';rows=['P,1,L','P,2,L','P,3,L'];pack=lambda r:json.dumps([h+'\n'.join(r)+'\n']);meta=json.dumps(dict(first=dict(snapshot='S',session='A',counter='A',covered=['L']),second=dict(snapshot='S',session='B',counter='B',covered=['L'])))
  for name,value in [('expected',pack(rows)),('first',pack(rows+[rows[0]])),('second',pack(rows[:2])),('meta',meta)]:page.locator('#'+name).fill(value)
  page.locator('#review').click();expect(page.locator('#status')).to_contain_text('3 records');expect(page.locator('#details tr')).to_have_count(2);expect(page.locator('#details')).to_contain_text('duplicate');expect(page.locator('#details')).to_contain_text('recount_disagreement')
  with page.expect_download() as d:page.locator('#export').click()
  result=json.loads(Path(d.value.path()).read_text());assert result['adjustment_allowed'] is False and len(result['details'])==2
  page.locator('#first').fill('invalid');expect(page.locator('#export')).to_be_disabled();expect(page.locator('#details tr')).to_have_count(0);page.locator('#review').click();expect(page.locator('#status')).to_have_text('Verification failed.');assert not errors;print('INVENTORY_V78_BROWSER_EXPORT_PASS')
  b.close()
finally:server.shutdown()
