"""Local browser integration: actual click controls, win, reset, no external requests."""
import functools,http.server,threading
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
        page.goto(base+'v13.html');expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        assert page.locator('#board span').count()==81
        expect(page.locator('#challenge')).to_contain_text('Optimal starting route:')
        page.locator('#hint').click();expect(page.locator('#hint-text')).to_contain_text('Try moving')
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        directions=page.evaluate("""async()=>{const {newGame,path,move}=await import('./engine.mjs');let g=newGame(17),out=[];for(const target of [...g.goals,80])for(const next of path(g,target)){const d=({1:'right','-1':'left',9:'down','-9':'up'})[next-g.pos];out.push(d);g=move(g,d);}return out;}""")
        for d in directions:page.locator(f'[data-dir="{d}"]').click()
        expect(page.locator('#status')).to_contain_text('Garden restored!')
        page.locator('#seed').fill('42');page.locator('#reset').click()
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        page.locator('#seed').fill('-1');page.locator('#reset').click()
        expect(page.locator('#status')).to_contain_text('Enter a whole-number seed')
        assert not errors and not external
        page.locator('#seed').fill('17')
        page.locator('#band').select_option('expert')
        page.locator('#generate').click()
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        moves=int(page.locator('#challenge').inner_text().split(': ')[1].split(' ')[0]);assert 29<=moves<=44
        page.locator('#hint').click()
        expect(page.locator('#assists')).to_contain_text('Hints: 1')
        direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
        page.locator(f'[data-dir="{direction}"]').click()
        page.locator('#undo').click()
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        expect(page.locator('#assists')).to_contain_text('Undos: 1')
        page.locator('#seed').fill('17')
        page.locator('#campaign').click()
        expect(page.locator('#expedition')).to_contain_text('Expedition 1/3')
        expect(page.locator('#next-level')).to_be_disabled()
        for i in range(3):
            for j in range(60):
                if 'Garden restored' in page.locator('#status').inner_text():break
                page.locator('#hint').click()
                direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
                page.locator(f'[data-dir="{direction}"]').click()
            expect(page.locator('#status')).to_contain_text('Garden restored')
            page.locator('#next-level').click()
        expect(page.locator('#expedition')).to_contain_text('Expedition complete!')
        expect(page.locator('#expedition-summary')).to_contain_text('Extra moves: 0')
        expect(page.locator('#undo')).to_be_disabled()
        expect(page.locator('#expedition-summary')).to_contain_text('Hints:')
        page.locator('#reset').click()
        expect(page.locator('#expedition-summary')).to_have_text('')
        expect(page.locator('#nearby')).to_contain_text('Open directions:')
        expect(page.locator('#board .wall')).to_have_count(18)
        assert page.locator('#board .wall').first.inner_text()=='▧'
        page.emulate_media(reduced_motion='reduce')
        assert page.locator('#board .goal').first.evaluate("(el)=>getComputedStyle(el).animationName")=='none'
        page.locator('#band').focus()
        old=page.locator('#status').inner_text()
        page.keyboard.press('ArrowDown')
        assert page.locator('#status').inner_text()==old
        page.locator('#key-mode').select_option('wasd')
        page.locator('#hint').click()
        direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
        page.locator('#board').focus()
        old=page.locator('#status').inner_text()
        page.keyboard.press({'up':'ArrowUp','down':'ArrowDown','left':'ArrowLeft','right':'ArrowRight'}[direction])
        assert page.locator('#status').inner_text()==old
        page.keyboard.press({'up':'w','down':'s','left':'a','right':'d'}[direction])
        expect(page.locator('#status')).to_contain_text('1 moves')
        assert not errors and not external
        page.locator('#seed').fill('17');page.locator('#reset').click()
        page.locator('#explore').check()
        expect(page.locator('#board .fog')).to_have_count(75)
        expect(page.locator('#discovery')).to_have_text('6/81 tiles discovered')
        page.locator('#hint').click()
        direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
        page.locator(f'[data-dir="{direction}"]').click()
        assert page.locator('#board .fog').count()<75
        page.locator('#explore').uncheck()
        expect(page.locator('#board .fog')).to_have_count(0)
        assert not errors and not external
        page.locator('#seed').fill('17');page.locator('#campaign').click()
        before=page.locator('#expedition').inner_text()
        page.locator('#seed').fill('-1');page.locator('#reset').click()
        expect(page.locator('#expedition')).to_have_text(before)
        page.locator('#hint').click()
        direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
        page.locator(f'[data-dir="{direction}"]').click()
        expect(page.locator('#expedition')).to_have_text(before)
        assert not errors and not external
        page.locator('#seed').fill('17');page.locator('#reset').click()
        page.locator('#explore').check();page.locator('#hint').click()
        direction=page.locator('#hint-text').inner_text().split(' ')[-1].rstrip('.')
        page.locator(f'[data-dir="{direction}"]').click()
        saved=page.locator('#status').inner_text()
        page.locator('#save').click();expect(page.locator('#save-status')).to_contain_text('World saved')
        page.reload();page.locator('#load').click()
        expect(page.locator('#status')).to_have_text(saved)
        expect(page.locator('#explore')).to_be_checked()
        page.locator('#delete-save').click();page.locator('#load').click()
        expect(page.locator('#status')).to_have_text(saved)
        expect(page.locator('#save-status')).to_contain_text('No valid saved world')
        assert not errors and not external
        with page.expect_download() as event:page.locator('#export-save').click()
        data=Path(event.value.path()).read_bytes()
        page.locator('#reset').click()
        page.locator('#import-save').set_input_files(dict(name='world.json',mimeType='application/json',buffer=data))
        expect(page.locator('#status')).to_have_text(saved)
        page.locator('#import-save').set_input_files(dict(name='bad.json',mimeType='application/json',buffer=b'{}'))
        expect(page.locator('#save-status')).to_contain_text('Invalid import')
        expect(page.locator('#status')).to_have_text(saved)
        assert not errors and not external
        # Delay file text to deterministically exercise the import cancellation race.
        page.evaluate("""()=>{window.savedText=File.prototype.text;File.prototype.text=function(){return new Promise(resolve=>{window.finishImport=()=>resolve(window.savedText.call(this));});};}""")
        page.locator('#import-save').set_input_files(dict(name='slow.json',mimeType='application/json',buffer=data))
        page.wait_for_function("typeof window.finishImport==='function'")
        page.locator('#seed').fill('42');page.locator('#reset').click()
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        page.evaluate("async()=>{window.finishImport();await new Promise(r=>setTimeout(r,50));}")
        page.wait_for_function("document.querySelector('#seed').value==='42'")
        page.evaluate("()=>{File.prototype.text=window.savedText;}")
        expect(page.locator('#status')).to_have_text('0/3 seeds recovered · 0 moves')
        assert not errors and not external
        b.close()
        print('SIGNAL_GARDEN_V13_RETEST_BROWSER_PASS mobile win reset invalid_seed no_external_requests')
finally:server.shutdown();server.server_close()
