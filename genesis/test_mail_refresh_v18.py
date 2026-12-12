"""Disposable Supabase Auth + Storage integration test. No hosted URLs accepted."""
import time,html,re,base64,json,sys,urllib.request,urllib.error,urllib.parse,subprocess,uuid,hashlib
from pathlib import Path
def main(status_path,policy_path,root):
    root=Path(root).resolve()
    config=json.loads(Path(status_path).read_text())
    url=config['API_URL'].rstrip('/');db=config['DB_URL']
    for address in (url,db):
        assert urllib.parse.urlsplit(address).hostname in ('127.0.0.1','localhost'), 'Non-local service refused'
    public=config.get('PUBLISHABLE_KEY') or config['ANON_KEY']
    admin=config.get('SECRET_KEY') or config['SERVICE_ROLE_KEY']
    assert public!=admin
    def req(method,path,key=public,token=None,body=None,content='application/json'):
        headers={'apikey':key,'Content-Type':content,'Cache-Control':'no-store'}
        if token:headers['Authorization']='Bearer '+token
        if body is not None and not isinstance(body,bytes):body=json.dumps(body).encode()
        request=urllib.request.Request(url+path,data=body,headers=headers,method=method)
        try:
            with urllib.request.urlopen(request,timeout=30) as resp:return resp.status,resp.read()
        except urllib.error.HTTPError as e:return e.code,e.read()
    def ok(res):
        code,body=res
        assert 200<=code<300,f'Unexpected HTTP status {code}'
        return json.loads(body) if body else {}
    def create(label):
        email=f'{label}-{uuid.uuid4().hex}@example.test';pw=uuid.uuid4().hex+'Aa1!'
        # Legacy local service role may be a JWT; new secret key is sent as apikey.
        user=ok(req('POST','/auth/v1/admin/users',admin,admin if admin.count('.')==2 else None,dict(email=email,password=pw,email_confirm=True)))
        login=ok(req('POST','/auth/v1/token?grant_type=password',public,None,dict(email=email,password=pw)))
        assert login['user']['id']==user['id']
        return user['id'],login['access_token'],login['user'],pw
    owner,owner_token,owner_user,owner_pw=create('owner');other,other_token,other_user,other_pw=create('other')
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-v','owner_uuid='+owner,'-f',str(Path(policy_path).resolve())],check=True,stdout=subprocess.DEVNULL)
    admin_token=admin if admin.count('.')==2 else None
    bucket='genesis-private-models'
    ok(req('POST','/storage/v1/bucket',admin,admin_token,dict(id=bucket,name=bucket,public=False)))
    info=ok(req('GET','/storage/v1/bucket/'+bucket,admin,admin_token));assert info['public'] is False
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-f',str(Path(__file__).parent/'browser_portability'/'active_session_fixture.sql')],check=True,stdout=subprocess.DEVNULL)
    for name in ('genesis.onnx','tokenizer.json','manifest.json'):
        payload=(root/name).read_bytes()
        ok(req('POST','/storage/v1/object/'+bucket+'/v1/'+name,admin,admin_token,payload,'application/octet-stream'))
    browser_test(root,req,owner_token,other_token,owner_user,other_user,url,public,config.get('MAILPIT_URL') or config.get('INBUCKET_URL') or 'http://127.0.0.1:54324')

import json,sys,threading,hashlib
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
def browser_test(root,req,owner_token,other_token,owner_user,other_user,url,public,mail):
    from playwright.sync_api import sync_playwright,expect
    assert urllib.parse.urlsplit(mail).hostname in ('127.0.0.1','localhost')
    mail=mail.rstrip('/')
    def token_from_mail(email):
        for _ in range(30):
            with urllib.request.urlopen(mail+'/api/v1/messages',timeout=5) as r:items=json.load(r).get('messages',[])
            for m in items:
                if not any(x.get('Address')==email for x in m.get('To',[])):continue
                with urllib.request.urlopen(mail+'/api/v1/message/'+urllib.parse.quote(m['ID'],safe=''),timeout=5) as r:msg=json.load(r)
                for link in re.findall(r'href=[\"\x27]([^\"\x27]+)',msg.get('HTML','')):
                    parsed=urllib.parse.urlsplit(html.unescape(link));q=urllib.parse.parse_qs(parsed.query)
                    if parsed.hostname in ('127.0.0.1','localhost') and parsed.path.endswith('/auth/v1/verify') and q.get('token') and q.get('type',[''])[0] in ('magiclink','email'):
                        redirect=q.get('redirect_to',['http://127.0.0.1:3000'])[0]; dest=urllib.parse.urlsplit(redirect)
                        assert dest.scheme=='http' and dest.hostname=='127.0.0.1' and dest.port==3000 and dest.path in ('','/','/index.html','/integrated_browser_fixture.html'), 'Unexpected disposable redirect target'
                        return [html.unescape(link),q['token'][0],q['type'][0]]
            time.sleep(1)
        raise RuntimeError('Local sign-in email not found')
    root=Path(root).resolve()
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['steps']==68 and manifest['max_total_variation']<1e-4
    assets={}
    for key,name in [('model','genesis.onnx'),('tokenizer','tokenizer.json')]:
        data=(root/name).read_bytes();assets[key]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    assert assets['model']['sha256']==manifest['sha256']
    (root/'trusted_assets.json').write_text(json.dumps(dict(assets=assets,manifest=manifest)))
    (root/'navigation_fixture.html').write_text('<!doctype html><title>Navigation test</title><p>Blank test page</p>')
    fixtures=json.loads((root/'fixtures.json').read_text())
    (root/'index.html').write_bytes((root/'integrated_browser_fixture.html').read_bytes())
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    with ThreadingHTTPServer(('127.0.0.1',3000),partial(QuietHandler,directory=str(root))) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}/'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':390,'height':844})
                errors=[];blocked=[];direct=[]
                config=dict(apiUrl=url,publicKey=public,ownerId=owner_user['id'])
                page.add_init_script('window.fixtureConfig = '+json.dumps(config))
                def guard(route):
                    u=route.request.url
                    if u.startswith(url+'/'):
                        direct.append((route.request.method,urllib.parse.urlsplit(u).path))
                        route.continue_();return
                    if not u.startswith(base):blocked.append(urllib.parse.urlsplit(u).hostname);route.abort();return
                    name=u[len(base):]
                    if name in ('genesis.onnx','tokenizer.json','manifest.json','fixtures.json'):route.abort();return
                    route.continue_()
                page.context.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)))
                page.goto(base+'integrated_browser_fixture.html');page.wait_for_function('window.fixture !== undefined')
                assert not page.evaluate('()=>fixture.redeem("invalid-token","email")')
                assert page.evaluate('e=>fixture.requestLink(e)',other_user['email'])
                other_link=token_from_mail(other_user['email'])
                try:page.goto(other_link[0]);page.wait_for_function('window.fixture !== undefined')
                except Exception:raise RuntimeError('Local nonowner link navigation failed') from None
                assert page.url in (base,base+'index.html',base+'integrated_browser_fixture.html') and page.evaluate('Boolean(fixture.testToken())')
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization required')
                assert page.evaluate('fixture.stats().downloads')==0
                assert page.evaluate('e=>fixture.requestLink(e)',owner_user['email'])
                owner_link=token_from_mail(owner_user['email'])
                try:page.goto(owner_link[0]);page.wait_for_function('window.fixture !== undefined')
                except Exception:raise RuntimeError('Local owner link navigation failed') from None
                assert page.url in (base,base+'index.html',base+'integrated_browser_fixture.html') and page.evaluate('Boolean(fixture.testToken())')
                try:replayed=page.evaluate('([h,t])=>fixture.redeem(h,t)',owner_link[1:])
                except Exception:raise RuntimeError('Replay verification request failed') from None
                assert not replayed
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_have_text('Ready',timeout=125000)
                assert page.evaluate('fixture.stats().downloads')==2
                samples=[]
                for r in fixtures:
                    page.get_by_label('Context',exact=True).fill(r['context']);page.get_by_label('Question',exact=True).fill(r['question'])
                    page.get_by_role('button',name='Ask Genesis').click()
                    expect(page.get_by_role('status')).to_have_text('Unverified neural response',timeout=30000)
                    result=page.evaluate('fixture.stats().lastResult')
                    assert result['generated_ids']==r['generated_ids'] and result['answer']==r['answer'] and result['verified'] is False
                    samples.append(dict(question=r['question'],actual=result['answer'],matched_tokens=len(result['generated_ids'])))
                assert page.evaluate('()=>fixture.refreshOwner()')
                expect(page.get_by_role('status')).to_have_text('Session refreshed; load model again')
                expect(page.locator('#answer')).to_be_empty()
                expect(page.get_by_role('button',name='Ask Genesis')).to_be_disabled()
                assert page.evaluate('fixture.stats().terminations')==1
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_have_text('Ready',timeout=125000)
                assert page.evaluate('fixture.stats().downloads')==4
                r=fixtures[0]
                page.get_by_label('Context',exact=True).fill(r['context']);page.get_by_label('Question',exact=True).fill(r['question'])
                page.get_by_role('button',name='Ask Genesis').click()
                expect(page.get_by_role('status')).to_have_text('Unverified neural response',timeout=30000)
                assert page.evaluate('fixture.stats().lastResult.generated_ids')==r['generated_ids']
                browser_token=page.evaluate('fixture.testToken()')
                assert browser_token and browser_token!=owner_token
                status,_=req('POST','/auth/v1/logout?scope=local',token=browser_token)
                assert 200<=status<300
                page.get_by_role('button',name='Ask Genesis').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization required')
                expect(page.locator('#answer')).to_be_empty()
                assert page.evaluate('fixture.stats().terminations')==2
                assert sum(method=='POST' and path.endswith('/auth/v1/token') for method,path in direct)==1
                assert sum(method=='POST' and path.endswith('/auth/v1/otp') for method,path in direct)==2
                assert sum(method=='GET' and path.endswith('/auth/v1/verify') for method,path in direct)==2
                assert sum(method=='POST' and path.endswith('/auth/v1/verify') for method,path in direct)==2
                assert any(path.endswith('/genesis.onnx') for _,path in direct) and any(path.endswith('/auth/v1/user') for _,path in direct)
                assert not errors and not blocked,(errors,blocked)
                report=dict(protocol='genesis-mail-refresh-v18',mailpit_email_received=True,browser_redirect_login=True,fragment_removed=True,refresh_rotation_verified=True,refresh_invalidation_verified=True,replay_denied=True,invalid_token_denied=True,direct_browser_requests=len(direct),nonowner_denied=True,revoked_answer_denied=True,matched_tokens=sum(s['matched_tokens'] for s in samples),actual_responses=samples,external_requests=blocked,page_errors=errors,caveat='Actual browser cross-origin HTTP to disposable local Supabase Auth and Storage, no relay. Hydrates session identity exclusively from server-verified user; default disposable redirect on port 3000; actual local email links navigated by Chromium; implicit redirect token consumed and fragment removed, in-memory only; explicit refresh rotation and worker reset verified if passed; no SDK or automatic refresh. No hosted deployment; no real email sent. Browser downloads cannot be remotely erased.')
                print(json.dumps(report),flush=True);(root/'integrated_summary.json').write_text(json.dumps(report,indent=2));browser.close()
        finally:server.shutdown();thread.join()
if __name__=='__main__':main(*sys.argv[1:])
