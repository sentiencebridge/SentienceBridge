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
  b=p.chromium.launch();page=b.new_page();base=f'http://127.0.0.1:{server.server_port}/';errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto(base+'inventory-v103.html')
  h='product,serial,location\n';rows=['P'+str(i%7)+','+str(i).zfill(6)+',L' for i in range(12000)];pack=lambda r:json.dumps([h+'\n'.join(r[i:i+1500])+'\n' for i in range(0,len(r),1500)]);meta=json.dumps(dict(first=dict(snapshot='S',session='A',counter='A',covered=['L']),second=dict(snapshot='S',session='B',counter='B',covered=['L'])))
  for name,value in [('expected',pack(rows)),('first',pack(rows+[rows[0]])),('second',pack(rows[:-1])),('meta',meta)]:page.locator('#'+name).fill(value)
  page.locator('#first-file').set_input_files({'name':'first.json','mimeType':'application/json','buffer':pack(rows+[rows[0]]).encode()});expect(page.locator('#status')).to_have_text('File imported; verify again.')
  page.locator('#save-draft').click();expect(page.locator('#draft-status')).to_have_text('Draft saved locally.');page.reload();page.locator('#load-draft').click();expect(page.locator('#draft-status')).to_have_text('Draft loaded; verify again.');expect(page.locator('#export')).to_be_disabled()
  page.locator('#draft-slot').select_option('B');expect(page.locator('#export')).to_be_disabled();page.locator('#load-draft').click();expect(page.locator('#draft-status')).to_have_text('No valid draft.');page.locator('#draft-slot').select_option('A');page.locator('#load-draft').click();expect(page.locator('#draft-status')).to_have_text('Draft loaded; verify again.')
  page.locator('#review').click();expect(page.locator('#status')).to_contain_text('12000 records');expect(page.locator('#location-summary')).to_have_text('L: 12000 expected rows');expect(page.locator('#location-review')).to_have_text('L: 2 review items');expect(page.locator('#details tr')).to_have_count(2);expect(page.locator('#details')).to_contain_text('duplicate');expect(page.locator('#details')).to_contain_text('recount_disagreement')
  page.locator('#reason-filter').select_option('duplicate');expect(page.locator('#details tr')).to_have_count(1);expect(page.locator('#details')).not_to_contain_text('recount_disagreement');page.locator('#reason-filter').select_option('all');expect(page.locator('#details tr')).to_have_count(2)
  page.locator('#location-filter').fill('other');expect(page.locator('#details tr')).to_have_count(0);page.locator('#location-filter').fill('L');expect(page.locator('#details tr')).to_have_count(2);page.locator('#location-filter').fill('')
  page.locator('#serial-filter').fill('000000');expect(page.locator('#details tr')).to_have_count(1);expect(page.locator('#visible-count')).to_have_text('1 visible review items');page.locator('#serial-filter').fill('');page.locator('#product-filter').fill('NO-SUCH');expect(page.locator('#details tr')).to_have_count(0);page.locator('#product-filter').fill('');expect(page.locator('#details tr')).to_have_count(2)
  page.locator('#reason-filter').select_option('duplicate')
  with page.expect_download() as recount:page.locator('#export-recount').click()
  assignments=json.loads(Path(recount.value.path()).read_text());assert len(assignments['assignments'])==2 and assignments['adjustment_allowed'] is False and len(assignments['input_sha256'])==64
  assert any(x['serial']=='000000' for x in assignments['assignments']);assert all(x['status']=='pending' and x['location']=='L' for x in assignments['assignments'])
  page.locator('#reason-filter').select_option('all')
  with page.expect_download() as d:page.locator('#export').click()
  result=json.loads(Path(d.value.path()).read_text());assert result['adjustment_allowed'] is False and len(result['report']['details'])==2 and len(result['input_sha256'])==64
  page.locator('#report-file').set_input_files({'name':'review.json','mimeType':'application/json','buffer':json.dumps(result).encode()});page.locator('#verify-report').click();expect(page.locator('#report-status')).to_contain_text('matches current counts');expect(page.locator('#export')).to_be_disabled()
  page.locator('#first-file').set_input_files({'name':'first-new.json','mimeType':'application/json','buffer':pack(rows+[rows[0]]).encode()});expect(page.locator('#status')).to_have_text('File imported; verify again.');expect(page.locator('#report-status')).to_have_text('');expect(page.locator('#export')).to_be_disabled()
  result['report']['adjustment_allowed']=True;page.locator('#report-file').set_input_files({'name':'tampered.json','mimeType':'application/json','buffer':json.dumps(result).encode()});page.locator('#verify-report').click();expect(page.locator('#report-status')).to_contain_text('does not match')
  page.locator('#first').fill('invalid');expect(page.locator('#export')).to_be_disabled();expect(page.locator('#export-recount')).to_be_disabled();expect(page.locator('#details tr')).to_have_count(0);page.locator('#review').click();expect(page.locator('#status')).to_have_text('Verification failed.');assert not errors;print('INVENTORY_V101_FILTER_RESET_PASS')
  page.locator('#expected').fill(pack(rows));page.locator('#first').fill(pack(rows+rows[:220]));page.locator('#second').fill(pack(rows));page.locator('#meta').fill(meta);page.locator('#review').click()
  expect(page.locator('#visible-count')).to_have_text('220 visible review items');expect(page.locator('#details tr')).to_have_count(100);page.locator('#next-page').click();expect(page.locator('#page-status')).to_have_text('Page 2 of 3');page.locator('#next-page').click();expect(page.locator('#details tr')).to_have_count(20);expect(page.locator('#next-page')).to_be_disabled();page.locator('#prev-page').click();expect(page.locator('#details tr')).to_have_count(100)
  page.locator('#jump-page').fill('3');page.locator('#jump-page').press('Tab');expect(page.locator('#page-status')).to_have_text('Page 3 of 3');expect(page.locator('#details tr')).to_have_count(20)
  page.locator('#jump-page').fill('99');page.locator('#jump-page').press('Tab');expect(page.locator('#page-status')).to_have_text('Page 3 of 3');page.locator('#product-filter').fill('NO-SUCH');expect(page.locator('#jump-page')).to_be_disabled();assert not errors
  page.locator('#product-filter').fill('');expect(page.locator('#reason-summary')).to_have_text('duplicate: 220');page.locator('#reason-filter').select_option('recount_disagreement');expect(page.locator('#reason-summary')).to_have_text('No matching discrepancies.');assert not errors
  expect(page.locator('#review-total')).to_have_text('220 total review items (unfiltered)');page.locator('#first').fill('invalid');expect(page.locator('#review-total')).to_have_text('');assert not errors
  expect(page.locator('#review-digest')).to_have_text('');page.locator('#first').fill(pack(rows+rows[:220]));page.locator('#review').click();expect(page.locator('#review-digest')).to_contain_text('Verified input SHA-256:');assert len(page.locator('#review-digest').inner_text().split(': ')[1])==64;assert not errors
  digest=page.locator('#review-digest').inner_text().split(': ')[1];page.locator('#expected-digest').fill(digest);page.locator('#compare-digest').click();expect(page.locator('#digest-match')).to_have_text('Input digest matches.');page.locator('#expected-digest').fill('0'*64);page.locator('#compare-digest').click();expect(page.locator('#digest-match')).to_have_text('Input digest differs.');assert not errors
  page.locator('#import-check').set_input_files({'name':'bad.json','mimeType':'application/json','buffer':b'{"fake":true}'});expect(page.locator('#import-check-result')).to_have_text('Imported receipt does not match.');expect(page.locator('#export')).to_be_enabled()
  with page.expect_download() as dl: page.locator('#export').click()
  page.locator('#import-check').set_input_files(str(dl.value.path()));expect(page.locator('#import-check-result')).to_have_text('Imported receipt matches verified inputs.');expect(page.locator('#export')).to_be_enabled();page.locator('#import-check-clear').click();expect(page.locator('#import-check-result')).to_have_text('');expect(page.locator('#export')).to_be_enabled()
  page.locator('#product-filter').fill('no such product');page.locator('#clear-review-filters').click();expect(page.locator('#product-filter')).to_have_value('');expect(page.locator('#reason-filter')).to_have_value('all');expect(page.locator('#export')).to_be_enabled()
  expect(page.locator('#verified-counts')).to_contain_text('Review items: 220');expect(page.locator('#verified-meta')).to_have_text('Review metadata: '+meta);page.locator('#meta').fill('changed');expect(page.locator('#verified-meta')).to_have_text('');expect(page.locator('#verified-counts')).to_have_text('');expect(page.locator('#export')).to_be_disabled()
  b.close()
finally:server.shutdown()
