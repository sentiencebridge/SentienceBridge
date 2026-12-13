import functools,http.server,threading,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
root=Path(__file__).resolve().parent
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(root)))
threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}/'
try:
    with sync_playwright() as p:
        b=p.chromium.launch();page=b.new_page(viewport={'width':390,'height':844});external=[];errors=[]
        def guard(route):
            if not route.request.url.startswith(base):external.append(route.request.url);route.abort()
            else:route.continue_()
        page.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(base+'inventory-verifier-v60.html')
        fixture=page.evaluate("""async()=>{const {provenanceReview}=await import('./inventory-provenance-v37.mjs');const {queue}=await import('./inventory-review-v19.mjs');const h='product,serial,location\\n',e=h+'P,001,A\\n',a=h,b=e,m=JSON.stringify({first:{snapshot:'S',session:'1',counter:'A',covered:['A']},second:{snapshot:'S',session:'2',counter:'B',covered:['A']}});const r=await provenanceReview(e,a,b,m);return {expected:e,first:a,second:b,metadata:m,report:JSON.stringify({...r,review_queue:queue(r).items})};}""")
        def upload(k,v):page.locator('#'+k).set_input_files(dict(name=k+'.txt',mimeType='text/plain',buffer=v.encode()))
        for k,v in fixture.items():upload(k,v)
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Matches recomputed report')
        report=json.loads(fixture['report']);report['rows'][0]['adjustment_allowed']=True
        upload('report',json.dumps(report));expect(page.locator('#status')).to_be_empty()
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Mismatch')
        upload('report',fixture['report']);upload('first',fixture['expected']);page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Mismatch')
        page.locator('#clear').click();expect(page.locator('#status')).to_be_empty()
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Invalid or incomplete')
        for k,v in fixture.items():upload(k,v)
        page.locator('#metadata').set_input_files(dict(name='bad.json',mimeType='application/json',buffer=b'\xff'))
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Invalid or incomplete')
        for k,v in fixture.items():upload(k,v)
        report=json.loads(fixture['report']);report['extra']=None
        upload('report',json.dumps(report))
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Mismatch')
        upload('report',fixture['report']);page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Matches recomputed report')
        upload('report',fixture['report'])
        upload('metadata','{"first":null,'+fixture['metadata'][1:])
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Invalid or incomplete')
        # A changed input must invalidate an in-flight verification, even if its original report was valid.
        for k,v in fixture.items():upload(k,v)
        page.evaluate("""()=>{window.orig=File.prototype.arrayBuffer;window.pending=[];File.prototype.arrayBuffer=function(){return new Promise(resolve=>window.pending.push(()=>resolve(window.orig.call(this))));};}""")
        page.locator('#verify').click()
        page.wait_for_function("window.pending.length===5")
        upload('first',fixture['expected'])
        page.evaluate("""async()=>{File.prototype.arrayBuffer=window.orig;for(const f of window.pending)f();await new Promise(r=>setTimeout(r,100));}""")
        expect(page.locator('#status')).to_be_empty()
        page.locator('#verify').click();expect(page.locator('#status')).to_contain_text('Mismatch')
        for k,v in fixture.items():upload(k,v)
        page.locator('#verify').click()
        expect(page.locator('#status')).to_contain_text('not operator authentication')
        # Clear is terminal even if an older valid verification completes later.
        page.evaluate("""()=>{window.orig=File.prototype.arrayBuffer;window.pending=[];File.prototype.arrayBuffer=function(){return new Promise(resolve=>window.pending.push(()=>resolve(window.orig.call(this))));};}""")
        page.locator('#verify').click();page.wait_for_function("window.pending.length===5")
        page.locator('#clear').click()
        page.evaluate("""async()=>{File.prototype.arrayBuffer=window.orig;for(const f of window.pending)f();await new Promise(r=>setTimeout(r,100));}""")
        expect(page.locator('#status')).to_be_empty()
        assert not external and not errors
        b.close()
        print('INVENTORY_V60_BROWSER_PASS valid tampered changed_source clear no_external_requests')
finally:server.shutdown();server.server_close()
