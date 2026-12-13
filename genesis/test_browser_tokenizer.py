import json,sys,threading
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
def main(root):
    from playwright.sync_api import sync_playwright
    root=Path(root).resolve()
    with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root))) as srv:
        thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{srv.server_port}/'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True);page=browser.new_page()
                errors=[];blocked=[]
                def guard(route):
                    if not route.request.url.startswith(base):blocked.append(route.request.url);route.abort()
                    else:route.continue_()
                page.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(base+'tokenizer_parity.html')
                try:page.wait_for_function("document.querySelector('#result').dataset.status !== 'running'",timeout=30000)
                except Exception:raise RuntimeError(str(errors))
                raw=page.locator('#result').inner_text();assert page.locator('#result').get_attribute('data-status')=='pass',raw
                assert not errors and not blocked,(errors,blocked)
                report=json.loads(raw);report.update(external_requests=blocked,page_errors=errors)
                (root/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);browser.close()
        finally:srv.shutdown();thread.join()
if __name__=='__main__':main(sys.argv[1])
