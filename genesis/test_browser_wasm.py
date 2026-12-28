import json,sys,threading
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
def main(root):
    from playwright.sync_api import sync_playwright
    root=Path(root).resolve()
    handler=partial(SimpleHTTPRequestHandler,directory=str(root))
    with ThreadingHTTPServer(('127.0.0.1',0),handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}/'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True)
                page=browser.new_page(viewport={'width':390,'height':844})
                blocked=[];errors=[]
                def guard(route):
                    if not route.request.url.startswith(base):
                        blocked.append(route.request.url);route.abort()
                    else:route.continue_()
                page.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(base+'wasm_parity.html')
                page.wait_for_function("document.querySelector('#result').dataset.status !== 'running'",timeout=240000)
                status=page.locator('#result').get_attribute('data-status')
                raw=page.locator('#result').inner_text()
                assert status=='pass',raw
                report=json.loads(raw);assert not blocked and not errors,(blocked,errors)
                report.update(external_requests=blocked,page_errors=errors)
                (root/'browser_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
                browser.close()
        finally:server.shutdown();thread.join()
if __name__=='__main__':main(sys.argv[1])
