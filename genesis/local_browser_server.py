"""Loopback-only research UI. No persistence, external calls, or production access."""
import argparse,json,socket
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
from local_chat import load,generate,format_request
import torch

ASSETS=Path(__file__).resolve().parent/'local_browser'
MAX_BODY=8192
def make_server(model,tok,port=0):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup();self.connection.settimeout(15)
        def log_message(self,*args):pass
        def permitted(self):
            host=f'127.0.0.1:{self.server.server_port}'
            return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host
        def reply(self,status,body,typ='application/json'):
            if isinstance(body,dict):body=json.dumps(body,allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type',typ)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header('X-Frame-Options','DENY')
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if not self.permitted():return self.reply(403,dict(error='Local origin required'))
            assets={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','application/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
            if self.path not in assets:return self.reply(404,dict(error='Not found'))
            name,typ=assets[self.path];self.reply(200,(ASSETS/name).read_bytes(),typ)
        def do_POST(self):
            if not self.permitted():return self.reply(403,dict(error='Local origin required'))
            if self.path!='/infer':return self.reply(404,dict(error='Not found'))
            if self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):return self.reply(415,dict(error='JSON required'))
            try:n=int(self.headers.get('Content-Length','-1'))
            except ValueError:return self.reply(400,dict(error='Invalid length'))
            if not 0<n<=MAX_BODY:return self.reply(413,dict(error='Invalid or excessive request size'))
            try:
                payload=json.loads(self.rfile.read(n))
                if not isinstance(payload,dict) or set(payload)!={'context','question'}:raise ValueError('Expected context and question')
                prompt=format_request(payload['context'],payload['question'])
                result=generate(model,tok,prompt)
                self.reply(200,dict(answer=result['answer'],generated_tokens=result['tokens'],stopped=result['stopped'],verified=False,engine='Genesis CPU'))
            except (ValueError,TypeError,UnicodeError,socket.timeout):
                self.reply(400,dict(error='Invalid request or input exceeds model context'))
    return HTTPServer(('127.0.0.1',port),Handler)
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tokenizer',required=True);p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    torch.set_num_threads(2);m,t=load(a.checkpoint,a.tokenizer)
    with make_server(m,t,a.port) as server:
        print(f'Local experimental Genesis: http://127.0.0.1:{server.server_port}',flush=True)
        server.serve_forever()
if __name__=='__main__':main()
