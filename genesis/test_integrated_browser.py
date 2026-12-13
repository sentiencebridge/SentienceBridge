import json,sys,threading,hashlib
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
def main(root):
    from playwright.sync_api import sync_playwright,expect
    root=Path(root).resolve()
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['steps']==68 and manifest['max_total_variation']<1e-4
    assets={}
    for key,name in [('model','genesis.onnx'),('tokenizer','tokenizer.json')]:
        data=(root/name).read_bytes();assets[key]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    assert assets['model']['sha256']==manifest['sha256']
    (root/'trusted_assets.json').write_text(json.dumps(dict(assets=assets,manifest=manifest)))
    fixtures=json.loads((root/'fixtures.json').read_text())
    with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root))) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}/'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':390,'height':844})
                errors=[];blocked=[]
                def guard(route):
                    if not route.request.url.startswith(base):blocked.append(route.request.url);route.abort()
                    else:route.continue_()
                page.context.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)));page.on('console',lambda msg:print('BROWSER '+msg.text,flush=True))
                page.goto(base+'integrated_browser_fixture.html')
                page.wait_for_function('window.fixture !== undefined')
                page.evaluate('fixture.nonowner()');page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization required')
                assert page.evaluate('fixture.stats().downloads')==0
                page.evaluate('fixture.owner()');page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_have_text('Ready',timeout=125000)
                assert page.evaluate('fixture.stats().downloads')==2
                samples=[]
                for r in fixtures:
                    page.get_by_label('Context',exact=True).fill(r['context']);page.get_by_label('Question',exact=True).fill(r['question'])
                    page.get_by_role('button',name='Ask Genesis').click()
                    expect(page.get_by_role('status')).to_have_text('Unverified neural response',timeout=30000)
                    result=page.evaluate('fixture.stats().lastResult')
                    assert result['generated_ids']==r['generated_ids'] and result['answer']==r['answer'] and result['verified'] is False,(r['question'],result)
                    samples.append(dict(question=r['question'],actual=result['answer'],matched_tokens=len(result['generated_ids'])))
                page.screenshot(path=str(root/'integrated_mobile.png'),full_page=True)
                page.get_by_role('button',name='Sign out').click()
                expect(page.locator('#answer')).to_have_text('');expect(page.get_by_label('Context',exact=True)).to_have_value('');expect(page.get_by_label('Question',exact=True)).to_have_value('')
                expect(page.get_by_role('button',name='Ask Genesis')).to_be_disabled()
                assert page.evaluate('fixture.stats().terminations')==1
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization required')
                assert page.evaluate('fixture.stats().downloads')==2
                assert not errors and not blocked,(errors,blocked)
                report=dict(protocol='genesis-integrated-browser-v1',actual_responses=samples,matched_tokens=sum(s['matched_tokens'] for s in samples),nonowner_denied=True,signout_cleared=True,worker_terminated=True,external_requests=blocked,page_errors=errors,caveat='Actual browser WASM inference and tokenizer, simulated owner authentication and loopback model delivery. No live Storage or real owner authentication validation, no Android performance claim or production deployment.')
                print(json.dumps(report),flush=True);(root/'integrated_summary.json').write_text(json.dumps(report,indent=2));browser.close()
        finally:server.shutdown();thread.join()
if __name__=='__main__':main(sys.argv[1])
