"""Local-only browser test with synthetic files and no uploads."""
import functools,http.server,threading,json,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parent
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):self.send_error(405)
def main():
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Handler,directory=str(root)))
    t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
    base=f'http://127.0.0.1:{server.server_port}/'
    h='product,serial,location\n'
    files={'expected':h+'P1,001,A\nP1,002,B\n','first':h+'P1,001,A\n','second':h+'P1,001,A\nP1,003,B\n','metadata':json.dumps(dict(first=dict(snapshot='S1',session='1',counter='A',covered=['A','B']),second=dict(snapshot='S1',session='2',counter='B',covered=['A','B'])))}
    try:
      with sync_playwright() as p:
        b=p.chromium.launch();page=b.new_page(viewport={'width':390,'height':844});requests=[];errors=[]
        def guard(route):
            requests.append((route.request.method,route.request.url))
            if route.request.method!='GET' or not route.request.url.startswith(base):route.abort()
            else:route.continue_()
        page.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(base+'inventory-local-v50.html')
        page.locator('#instructions summary').click()
        expect(page.locator('#instructions')).to_contain_text('product,serial,location')
        expect(page.locator('#instructions')).to_contain_text('keep them private')
        for k in files:
            page.locator('#template-type').select_option(k)
            with page.expect_download() as event:page.locator('#template').click()
            dl=event.value;assert dl.suggested_filename=='sample-'+k+('.json' if k=='metadata' else '.csv')
            sample=Path(dl.path()).read_text()
            if k=='metadata':assert json.loads(sample)['first']['snapshot']=='DEMO'
            else:assert sample.startswith('product,serial,location\n')
        page.locator('#demo').click()
        expect(page.locator('#summary')).to_contain_text('Synthetic example loaded')
        page.locator('#run').click();expect(page.locator('#summary')).to_have_text('3 records; 2 require review; 2 matching recount outcomes.')
        page.locator('#clear').click()
        assert all(page.locator('#'+k).input_value()=='' for k in files)
        for key,value in files.items():page.locator('#'+key).set_input_files(dict(name=key+('.json' if key=='metadata' else '.csv'),mimeType='text/plain',buffer=value.encode()))
        page.locator('#run').click();expect(page.locator('#output')).to_contain_text('review_only')
        expect(page.locator('#summary')).to_have_text('3 records; 2 require review; 2 matching recount outcomes.')
        result=json.loads(page.locator('#output').inner_text())
        assert result['source_sha256']=={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
        assert result['provenance']=='exact_input_text_not_authenticated'
        assert [r['recount_agrees'] for r in result['rows']]==[True,True,False]
        assert result['rows'][0]['serial']=='001' and not any(r['adjustment_allowed'] for r in result['rows'])
        assert [x['serial'] for x in result['review_queue']]==['003','002']
        assert all(not x['adjustment_allowed'] for x in result['review_queue'])
        expect(page.locator('#review-table')).to_be_visible()
        expect(page.locator('#review-rows tr')).to_have_count(2)
        expect(page.locator('#review-rows tr').first).to_contain_text('003')
        assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
        page.locator('#review-search').fill('003')
        expect(page.locator('#review-rows tr')).to_have_count(1)
        expect(page.locator('#review-rows tr').first).to_contain_text('003')
        page.locator('#review-search').fill('3')
        expect(page.locator('#visible-count')).to_have_text('0 of 2 review items shown')
        page.locator('#review-search').fill('')
        page.locator('#reason-filter').select_option('consistent_discrepancy')
        expect(page.locator('#review-rows tr')).to_have_count(1)
        expect(page.locator('#review-rows tr').first).to_contain_text('002')
        expect(page.locator('#visible-count')).to_have_text('1 of 2 review items shown')
        assert json.loads(page.locator('#output').inner_text())==result
        with page.expect_download() as event:
            page.locator('#export').click()
        dl=event.value;assert dl.suggested_filename=='inventory-review.json'
        assert json.loads(Path(dl.path()).read_text())==result
        page.locator('#reason-filter').select_option('duplicate')
        expect(page.locator('#review-table')).to_be_hidden()
        expect(page.locator('#visible-count')).to_have_text('0 of 2 review items shown')
        # Merely selecting a different file must invalidate the old findings.
        page.locator('#second').set_input_files(dict(name='replacement.csv',mimeType='text/csv',buffer=files['second'].encode()))
        expect(page.locator('#output')).to_be_empty()
        expect(page.locator('#summary')).to_be_empty()
        expect(page.locator('#review-table')).to_be_hidden()
        expect(page.locator('#reason-filter')).to_be_disabled()
        expect(page.locator('#export')).to_be_disabled()
        expect(page.locator('#review-search')).to_be_disabled()
        expect(page.locator('#review-search')).to_have_value('')
        expect(page.locator('#visible-count')).to_be_empty()
        page.locator('#run').click();expect(page.locator('#output')).to_contain_text('review_only')
        # Coverage conflicts withhold stale review and export.
        page.locator('#second').set_input_files(dict(name='outside.csv',mimeType='text/csv',buffer=(h+'P1,001,C\n').encode()))
        page.locator('#run').click()
        expect(page.locator('#output')).to_contain_text('Coverage conflict')
        expect(page.locator('#export')).to_be_disabled()
        expect(page.locator('#review-table')).to_be_hidden()
        expect(page.locator('#input-error')).to_contain_text('Review count metadata')
        badmeta=json.loads(files['metadata']);badmeta['second']['counter']='A '
        page.locator('#metadata').set_input_files(dict(name='alias.json',mimeType='application/json',buffer=json.dumps(badmeta).encode()))
        page.locator('#second').set_input_files(dict(name='second.csv',mimeType='text/csv',buffer=files['second'].encode()))
        page.locator('#run').click()
        expect(page.locator('#output')).to_have_text('Invalid or incomplete input')
        expect(page.locator('#export')).to_be_disabled()
        expect(page.locator('#review-table')).to_be_hidden()
        page.locator('#demo').click();page.locator('#run').click()
        expect(page.locator('#review-table')).to_be_visible()
        expect(page.get_by_role('columnheader',name='Expected location')).to_be_visible()
        data=json.loads(page.locator('#output').inner_text());assert all('locations' in r for r in data['rows'])
        # Exercise real CSP enforcement, not just passive observation.
        csp=page.evaluate("""async () => {try {await fetch('/blocked-probe');return false}catch {return true}}""")
        assert csp and not any(u.endswith('/blocked-probe') for m,u in requests)
        # Malformed data must not produce a partial report.
        page.locator('#second').set_input_files(dict(name='bad.csv',mimeType='text/csv',buffer=b'product,serial,location\\n=1,001,A\\n'))
        page.locator('#run').click();expect(page.locator('#output')).to_have_text('Invalid or incomplete input');expect(page.locator('#summary')).to_be_empty()
        page.locator('#clear').click();expect(page.locator('#output')).to_be_empty()
        assert all(page.locator('#'+k).input_value()=='' for k in files)
        page.locator('#run').click();expect(page.locator('#output')).to_have_text('Invalid or incomplete input')
        expect(page.locator('#input-error')).to_have_text('Choose Expected CSV.')
        page.locator('#expected').set_input_files(dict(name='large.csv',mimeType='text/plain',buffer=b'x'*100001))
        for k in ('first','second','metadata'):page.locator('#'+k).set_input_files(dict(name=k+'.txt',mimeType='text/plain',buffer=files[k].encode()))
        page.locator('#run').click();expect(page.locator('#input-error')).to_have_text('Expected CSV exceeds 100,000 bytes.')
        expect(page.locator('#export')).to_be_disabled()
        for k,v in files.items():page.locator('#'+k).set_input_files(dict(name=k+'.txt',mimeType='text/plain',buffer=v.encode()))
        for malformed in (b'\xef\xbb\xbf'+files['metadata'].encode(),b'\xff'):
            page.locator('#metadata').set_input_files(dict(name='bad.json',mimeType='application/json',buffer=malformed))
            page.locator('#run').click();expect(page.locator('#output')).to_have_text('Invalid or incomplete input')
            expect(page.locator('#export')).to_be_disabled()
        page.locator('#metadata').set_input_files(dict(name='duplicate.json',mimeType='application/json',buffer=('{"first":null,'+files['metadata'][1:]).encode()))
        page.locator('#run').click();expect(page.locator('#output')).to_have_text('Invalid or incomplete input')
        expect(page.locator('#export')).to_be_disabled()
        assert not errors and all(m=='GET' and u.startswith(base) for m,u in requests)
        b.close()
        print(json.dumps(dict(protocol='enterprise-browser-v50',synthetic_report=result,source_text_hashes_verified=True,location_evidence_verified=True,identity_alias_withheld=True,coverage_conflict_withheld=True,sample_downloads_verified=True,accessible_error_verified=True,input_instructions_verified=True,synthetic_demo_verified=True,mobile_layout_verified=True,exact_serial_search=True,local_export_verified=True,filter_verified=True,accessible_review_table=True,file_change_invalidated=True,summary_verified=True,csp_blocked=True,malformed_report_withheld=True,clear_passed=True,invalid_input_passed=True,external_requests=0,page_errors=errors,caveat='Local Chromium fixture; not deployed, no demand or authenticated operator evidence.')),flush=True)
    finally:server.shutdown();server.server_close()
if __name__=='__main__':main()
