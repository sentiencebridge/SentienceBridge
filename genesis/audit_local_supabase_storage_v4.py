"""Disposable Supabase Auth + Storage integration test. No hosted URLs accepted."""
import base64,json,sys,urllib.request,urllib.error,urllib.parse,subprocess,uuid,hashlib
from pathlib import Path
def main(status_path,policy_path):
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
        return user['id'],login['access_token'],email,pw
    owner,owner_token,_,_=create('owner');other,other_token,other_email,other_pw=create('other')
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-v','owner_uuid='+owner,'-f',str(Path(policy_path).resolve())],check=True,stdout=subprocess.DEVNULL)
    admin_token=admin if admin.count('.')==2 else None
    bucket='genesis-private-models'
    ok(req('POST','/storage/v1/bucket',admin,admin_token,dict(id=bucket,name=bucket,public=False)))
    info=ok(req('GET','/storage/v1/bucket/'+bucket,admin,admin_token));assert info['public'] is False
    asset=bytes(range(256))*38244 # about 9.79 MB, synthetic not neural weights
    obj='/storage/v1/object/'+bucket+'/v1/genesis.onnx'
    ok(req('POST',obj,admin,admin_token,asset,'application/octet-stream'))
    ok(req('POST','/storage/v1/object/'+bucket+'/v2/unapproved.onnx',admin,admin_token,b'unapproved','application/octet-stream'))
    read='/storage/v1/object/authenticated/'+bucket+'/v1/genesis.onnx'
    status,body=req('GET',read,public,owner_token);assert status==200 and hashlib.sha256(body).digest()==hashlib.sha256(asset).digest()
    checks={}
    # Verify immutable user UUID authorization, not editable profile metadata.
    ok(req('PUT','/auth/v1/user',public,other_token,dict(data={'owner':True,'creator':True,'owner_uuid':owner})))
    refreshed=ok(req('POST','/auth/v1/token?grant_type=password',public,None,dict(email=other_email,password=other_pw)))
    assert refreshed['user']['user_metadata']['owner'] is True and refreshed['user']['id']==other
    other_token=refreshed['access_token']
    status,_=req('GET',read,public,other_token);assert 400<=status<500;checks['metadata_claim']=status
    status,_=req('GET',read,public,'invalid-token');assert 400<=status<500;checks['invalid_token']=status
    for name,payload in [('tokenizer.json',b'{"fixture":true}'),('manifest.json',b'{"fixture":true}')]:
        ok(req('POST','/storage/v1/object/'+bucket+'/v1/'+name,admin,admin_token,payload,'application/json'))
        path='/storage/v1/object/authenticated/'+bucket+'/v1/'+name
        status,body=req('GET',path,public,owner_token);assert status==200 and body==payload
        status,_=req('GET',path,public,other_token);assert 400<=status<500;checks['nonowner_'+name]=status
    for label,path,token in [('anonymous',read,None),('nonowner',read,other_token),('unapproved_path','/storage/v1/object/authenticated/'+bucket+'/v2/unapproved.onnx',owner_token),('public_route','/storage/v1/object/public/'+bucket+'/v1/genesis.onnx',None)]:
        status,_=req('GET',path,public,token);assert 400<=status<500,(label,status);checks[label]=status
    for label,method,path,payload in [('insert','POST','/storage/v1/object/'+bucket+'/v1/extra.onnx',b'no'),('update','PUT',obj,b'no'),('delete','DELETE',obj,None)]:
        status,_=req(method,path,public,owner_token,payload,'application/octet-stream')
        # Some APIs report success when zero rows were affected. Verify bytes
        # and absence, rather than relying on status alone.
        assert status<500,(label,status);checks[label+'_http']=status
    status,body=req('GET',read,public,owner_token);assert status==200 and body==asset
    status,_=req('GET','/storage/v1/object/authenticated/'+bucket+'/v1/extra.onnx',admin,admin_token);assert 400<=status<500
    # Observe logout behavior for the disposable owner's own previously issued token.
    # JWT is decoded solely to inspect the fixture's session ID; not authentication.
    payload=owner_token.split('.')[1]
    sid=str(uuid.UUID(json.loads(base64.urlsafe_b64decode(payload+'='*((-len(payload))%4)))['session_id']))
    def active():
        q="SELECT count(*) FROM auth.sessions WHERE id='"+sid+"'::uuid AND user_id='"+str(uuid.UUID(owner))+"'::uuid"
        return int(subprocess.check_output(['psql',db,'-At','-c',q],text=True).strip())
    assert active()==1
    # Fixture-only restrictive policy complements existing owner UUID checks.
    subprocess.run(['psql',db,'-v','ON_ERROR_STOP=1','-f',str(Path(__file__).parent/'browser_portability'/'active_session_fixture.sql')],check=True,stdout=subprocess.DEVNULL)
    status,body=req('GET',read,public,owner_token);assert status==200 and body==asset
    status,_=req('GET',read,public,other_token);assert 400<=status<500
    status,_=req('POST','/auth/v1/logout?scope=local',public,owner_token);assert 200<=status<300
    assert active()==0
    post_status,_=req('GET',read,public,owner_token)
    assert 400<=post_status<500, 'Revoked session still allowed'
    # Report behavior, do not assert a raw Storage revocation guarantee.
    print(json.dumps(dict(protocol='genesis-local-supabase-storage-v4',session_before=1,session_after=0,post_logout_storage_http=post_status,owner_download=True,bytes=len(asset),denials=checks,unchanged=True,caveat='Real local Auth and Storage APIs, synthetic model-sized bytes and disposable accounts only. Local restrictive session policy only; hosted cache behavior and downloaded copies are not tested.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
