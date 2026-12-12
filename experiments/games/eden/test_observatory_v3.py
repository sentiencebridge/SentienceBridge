import functools,http.server,threading,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
from replay_v3 import replay
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(Path(__file__).resolve().parent)))
threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}/'
try:
    with sync_playwright() as p:
        browser=p.chromium.launch();page=browser.new_page(viewport={'width':390,'height':844});errors=[];external=[]
        def guard(route):
            if not route.request.url.startswith(base):external.append(route.request.url);route.abort()
            else:route.continue_()
        page.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(base+'observatory-v3.html')
        frames=replay()
        page.locator('#file').set_input_files(dict(name='replay.json',mimeType='application/json',buffer=json.dumps(dict(schema='eden.replay.v3',frames=frames)).encode()))
        expect(page.locator('#world span')).to_have_count(49)
        expect(page.locator('#status')).to_contain_text('Turn 0')
        page.locator('#turn').fill(str(len(frames)-1))
        expect(page.locator('#status')).to_have_text(f"Turn {len(frames)-1} · Delivered {frames[-1]['world']['delivered']}/8")
        page.locator('#file').set_input_files(dict(name='bad.json',mimeType='application/json',buffer=b'{}'))
        expect(page.locator('#status')).to_have_text('Invalid replay')
        expect(page.locator('#turn')).to_be_disabled()
        assert not errors and not external
        browser.close()
        print('EDEN_V3_BROWSER_PASS',len(frames))
finally:server.shutdown();server.server_close()
