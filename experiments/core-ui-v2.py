"""Loopback-only local neural demonstration. Never expose this server publicly."""
import secrets,json,importlib.util,pathlib
from http.server import HTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
ROOT=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('core',ROOT/'core-prototype-v1.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
core=mod.Core();token=secrets.token_urlsafe(32)
HOST='127.0.0.1:8766';ORIGIN='http://'+HOST
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,status,body,kind='application/json'):
  data=body.encode();self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'");self.end_headers();self.wfile.write(data)
 def do_GET(self):
  if self.headers.get('Host')!=HOST:return self.send(403,'{}')
  if self.path=='/':return self.send(200,(ROOT/'core-ui.html').read_text().replace('SESSION_TOKEN',token),'text/html; charset=utf-8')
  if self.path=='/ui.js':return self.send(200,(ROOT/'core-ui.js').read_text(),'text/javascript; charset=utf-8')
  self.send(404,'{}')
 def do_POST(self):
  if self.path!='/infer' or self.headers.get('Host')!=HOST or self.headers.get('Origin')!=ORIGIN or not secrets.compare_digest(self.headers.get('X-Local-Token',''),token):return self.send(403,'{}')
  try:
   n=int(self.headers.get('Content-Length','0'))
   if not 0<n<=4096:raise ValueError('request size')
   self.connection.settimeout(3)
   r=json.loads(self.rfile.read(n))
   result=mod.dispatch(core,r)
   self.send(200,json.dumps(result))
  except (ValueError,TypeError,KeyError,TimeoutError):self.send(400,json.dumps({'error':'Invalid bounded request'}))
if __name__=='__main__':
 print('Local neural prototype: '+ORIGIN,flush=True);HTTPServer(('127.0.0.1',8766),Handler).serve_forever()
