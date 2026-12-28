"""Disposable Supabase Auth + Storage integration test. No hosted URLs accepted."""
import base64,json,sys,urllib.request,urllib.error,urllib.parse,subprocess,uuid,hashlib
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
    owner,owner_token,owner_user,_=create('owner');other,other_token,other_user,_=create('other')
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-v','owner_uuid='+owner,'-f',str(Path(policy_path).resolve())],check=True,stdout=subprocess.DEVNULL)
    admin_token=admin if admin.count('.')==2 else None
    bucket='genesis-private-models'
    ok(req('POST','/storage/v1/bucket',admin,admin_token,dict(id=bucket,name=bucket,public=False)))
    info=ok(req('GET','/storage/v1/bucket/'+bucket,admin,admin_token));assert info['public'] is False
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-f',str(Path(__file__).parent/'browser_portability'/'active_session_fixture.sql')],check=True,stdout=subprocess.DEVNULL)
    for name in ('genesis.onnx','tokenizer.json','manifest.json'):
        payload=(root/name).read_bytes()
        ok(req('POST','/storage/v1/object/'+bucket+'/v1/'+name,admin,admin_token,payload,'application/octet-stream'))
    browser_test(root,req,owner_token,other_token,owner_user,other_user)

import json,sys,threading,hashlib
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
def browser_test(root,req,owner_token,other_token,owner_user,other_user):
    from playwright.sync_api import sync_playwright,expect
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
    with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=str(root))) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}/'
        try:
            with sync_playwright() as p:
                browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':390,'height':844})
                errors=[];blocked=[];race={'armed':False,'auth_calls':0,'revoked':False};download_fault={'armed':False,'injected':False}
                def guard(route):
                    url=route.request.url
                    if not url.startswith(base):blocked.append(url);route.abort();return
                    name=url[len(base):]
                    token=route.request.headers.get('authorization','').removeprefix('Bearer ')
                    if name=='fixture-sessions':
                        route.fulfill(status=200,content_type='application/json',headers={'Cache-Control':'no-store'},body=json.dumps(dict(owner=dict(user=owner_user,access_token=owner_token),other=dict(user=other_user,access_token=other_token))));return
                    if name=='fixture-user':
                        if race['armed']:
                            race['auth_calls']+=1
                            if race['auth_calls']==2:
                                race['revoked']=True
                                # Deliver a valid but late response after the controller deadline.
                                import time
                                time.sleep(11)
                        status,body=req('GET','/auth/v1/user',token=token)
                        if 200<=status<300:
                            user=json.loads(body)
                            if user.get('id')==owner_user['id']:
                                # Check a small protected asset under active-session RLS.
                                # Never substitute a stale UI claim for a server decision.
                                check,_=req('GET','/storage/v1/object/authenticated/genesis-private-models/v1/manifest.json',token=token)
                                if not 200<=check<300:status,body=403,b'{}'
                    elif name=='fixture-logout' and route.request.method=='POST':status,body=req('POST','/auth/v1/logout?scope=local',token=token)
                    elif name in ('fixture-storage/genesis.onnx','fixture-storage/tokenizer.json'):
                        if download_fault['armed']:
                            download_fault['armed']=False;download_fault['injected']=True
                            import time
                            time.sleep(11)
                        status,body=req('GET','/storage/v1/object/authenticated/genesis-private-models/v1/'+name.split('/')[-1],token=token)
                    elif name in ('genesis.onnx','tokenizer.json'):route.abort();return
                    else:route.continue_();return
                    route.fulfill(status=status,body=body,headers={'Cache-Control':'no-store'})

                page.context.route('**/*',guard);page.on('pageerror',lambda e:errors.append(str(e)));page.on('console',lambda msg:print('BROWSER '+msg.text,flush=True))
                page.goto(base+'integrated_browser_fixture.html')
                page.wait_for_function('window.fixture !== undefined')
                page.evaluate('fixture.nonowner()');page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization required')
                assert page.evaluate('fixture.stats().downloads')==0
                page.evaluate('fixture.owner()');download_fault['armed']=True;page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Model download timed out',timeout=30000)
                assert download_fault['injected'] and page.evaluate('fixture.stats().workerStarts')==0
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_have_text('Ready',timeout=125000)
                assert page.evaluate('fixture.stats().downloads')==3
                samples=[]
                for r in fixtures:
                    page.get_by_label('Context',exact=True).fill(r['context']);page.get_by_label('Question',exact=True).fill(r['question'])
                    page.get_by_role('button',name='Ask Genesis').click()
                    expect(page.get_by_role('status')).to_have_text('Unverified neural response',timeout=30000)
                    result=page.evaluate('fixture.stats().lastResult')
                    assert result['generated_ids']==r['generated_ids'] and result['answer']==r['answer'] and result['verified'] is False,(r['question'],result)
                    samples.append(dict(question=r['question'],actual=result['answer'],matched_tokens=len(result['generated_ids'])))
                page.screenshot(path=str(root/'integrated_mobile.png'),full_page=True)
                # Revoke from the server while browser still holds its old session;
                # do not dispatch any sign-out notification to the client.
                # Revoke at the post-inference authorization request, after the real worker has answered.
                race['armed']=True
                page.get_by_label('Context',exact=True).fill('My name is Test User.')
                page.get_by_label('Question',exact=True).fill('What is my name?')
                page.get_by_role('button',name='Ask Genesis').click()
                expect(page.get_by_role('status')).to_contain_text('Owner authorization timed out',timeout=30000)
                race['armed']=False
                assert race['revoked'] and race['auth_calls']==2
                revoked,_=req('GET','/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx',token=owner_token)
                assert revoked==200 # session remains valid; only verification endpoint failed
                expect(page.locator('#answer')).to_have_text('');expect(page.get_by_label('Context',exact=True)).to_have_value('');expect(page.get_by_label('Question',exact=True)).to_have_value('')
                expect(page.get_by_role('button',name='Ask Genesis')).to_be_disabled()
                assert page.evaluate('fixture.stats().terminations')==1
                # Service restored: reinitialize under the still-valid owner session.
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_have_text('Ready',timeout=125000)
                assert page.evaluate('fixture.stats().downloads')==5
                # Exercise page lifecycle after the authenticated model recovers.
                # Dispatch the event explicitly; this is not a real BFCache navigation.
                page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide',{persisted:true}))")
                expect(page.get_by_role('button',name='Ask Genesis')).to_be_disabled()
                expect(page.locator('#answer')).to_be_empty()
                assert page.evaluate('fixture.stats().terminations')==2
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text('Already active or closed')
                assert page.evaluate('fixture.stats().downloads')==5
                # Navigate away, revoke the session, then return with stale fixture token.
                page.goto(base+'navigation_fixture.html')
                status,_=req('POST','/auth/v1/logout?scope=local',token=owner_token)
                assert 200<=status<300
                page.go_back();page.wait_for_function('window.fixture !== undefined')
                expect(page.get_by_role('button',name='Ask Genesis')).to_be_disabled()
                expect(page.locator('#answer')).to_be_empty()
                before=page.evaluate('fixture.stats().downloads')
                page.get_by_role('button',name='Load model').click()
                expect(page.get_by_role('status')).to_contain_text(__import__('re').compile('Owner authorization required|Already active or closed'))
                assert page.evaluate('fixture.stats().downloads')==before
                revoked_status,_=req('GET','/storage/v1/object/authenticated/genesis-private-models/v1/genesis.onnx',token=owner_token)
                assert 400<=revoked_status<500
                assert not errors and not blocked,(errors,blocked)
                report=dict(protocol='genesis-integrated-real-local-v10',navigation_return_denied=True,revoked_storage_http=revoked_status,asset_timeout_recovery=True,pagehide_cleanup=True,closed_restart_denied=True,post_inference_verifier_timeout=True,answer_withheld=True,active_storage_http=revoked,actual_responses=samples,matched_tokens=sum(s['matched_tokens'] for s in samples),nonowner_denied=True,verification_failure_cleared=True,worker_terminated=True,external_requests=blocked,page_errors=errors,caveat='Updated staged controller with actual WASM inference and disposable local Storage through a test relay; 11-second delayed valid authorization response injected after actual inference; controller deadline 10 seconds; asset delivery also delayed beyond a 10-second deadline before worker initialization; no hosted performance claim; protected manifest request enforces active-session check at each authorization. Pagehide explicitly dispatched, then actual navigation and back after server revocation; BFCache hit not established. This is a fixture relay, not a hosted endpoint. Already downloaded copies cannot be revoked. Not hosted authentication, CDN, Android, or production.')
                print(json.dumps(report),flush=True);(root/'integrated_summary.json').write_text(json.dumps(report,indent=2));browser.close()
        finally:server.shutdown();thread.join()


if __name__=='__main__':main(*sys.argv[1:])
