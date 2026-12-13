"""Exercise the actual Genesis local UI with a headless Chromium browser."""
import json,sys,threading
from pathlib import Path
import torch
from local_chat import load,generate,format_request
from local_browser_server import make_server

def main(root,out):
    from playwright.sync_api import sync_playwright,expect
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    model,tok=load(next(root.rglob('control_contextual_query.pt')),next(root.rglob('tokenizer.json')))
    with make_server(model,tok) as srv:
        worker=threading.Thread(target=srv.serve_forever,daemon=True);worker.start()
        base=f'http://127.0.0.1:{srv.server_port}'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True)
                reports=[]
                for viewport in [{'width':390,'height':844},{'width':1280,'height':800}]:
                    context=browser.new_context(viewport=viewport)
                    page=context.new_page();errors=[];blocked=[]
                    page.on('pageerror',lambda exc:errors.append(str(exc)))
                    def guard(route):
                        if not route.request.url.startswith(base+'/'):
                            blocked.append(route.request.url);route.abort()
                        else:route.continue_()
                    page.route('**/*',guard)
                    page.goto(base);expect(page.get_by_role('heading',name='Genesis',exact=True)).to_be_visible()
                    expect(page.get_by_text('Experimental, unverified responses.',exact=False)).to_be_visible()
                    samples=[]
                    for ctx,q in [('My name is Tavi Nolu.','What is my name?'),('I enjoy reading ancient maps.','What do I enjoy doing?'),('','What is the meaning of life?')]:
                        page.get_by_label('Evidence / conversation context').fill(ctx)
                        page.get_by_label('Question').fill(q)
                        with page.expect_response(lambda r:r.url==base+'/infer' and r.request.method=='POST',timeout=30000) as info:
                            page.get_by_role('button',name='Ask Genesis').click()
                        response=info.value;assert response.ok
                        result=response.json();expected=generate(model,tok,format_request(ctx,q))['answer']
                        assert result['answer']==expected and result['verified'] is False
                        expect(page.locator('#answer')).to_have_text(expected or '(empty response)')
                        expect(page.get_by_role('status')).to_contain_text('Unverified')
                        expect(page.get_by_role('button',name='Ask Genesis')).to_be_enabled()
                        samples.append(dict(question=q,actual=expected))
                    page.screenshot(path=str(out/f"viewport-{viewport['width']}.png"),full_page=True)
                    page.get_by_label('Question').fill('<end>')
                    with page.expect_response(lambda r:r.url==base+'/infer') as info:page.get_by_role('button',name='Ask Genesis').click()
                    assert info.value.status==400
                    expect(page.get_by_role('status')).to_contain_text('Invalid request')
                    expect(page.get_by_role('button',name='Ask Genesis')).to_be_enabled()
                    assert not errors and not blocked,(errors,blocked)
                    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
                    reports.append(dict(viewport=viewport,samples=samples,invalid_request_recovered=True,external_requests=blocked,page_errors=errors))
                    context.close()
                browser.close()
            report=dict(protocol='genesis-graphical-browser-v1',reports=reports,caveat='Headless Chromium desktop and mobile-width viewport checks on loopback only. Actual frozen Genesis checkpoint, no remote authentication, production access, persistence, or semantic accuracy guarantee.')
            print(json.dumps(report),flush=True);(out/'summary.json').write_text(json.dumps(report,indent=2))
        finally:srv.shutdown();worker.join()
if __name__=='__main__':main(*sys.argv[1:])
