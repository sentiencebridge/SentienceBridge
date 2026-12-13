// Isolated loopback-only proof of networking. Not a hosted game or production authentication.
import {createServer} from 'node:http';import {createRoom42} from './coop-room-v42.mjs';
export function createCoopServer(){const room=createRoom42(),server=createServer(async(req,res)=>{const send=(code,obj)=>{res.writeHead(code,{'Content-Type':'application/json','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(JSON.stringify(obj));};
 try{if(req.method!=='POST')return send(405,{ok:false});let raw='';for await(const chunk of req){raw+=chunk;if(raw.length>512){return send(413,{ok:false});}}const body=JSON.parse(raw||'{}');if(!body||typeof body!=='object'||Array.isArray(body))return send(400,{ok:false});const auth=req.headers.authorization??'',token=auth.startsWith('Bearer ')?auth.slice(7):'';
 if(req.url==='/join'){if(Object.keys(body).join(',')!=='id')return send(400,{ok:false});const key=room.join(body.id);return send(key?200:409,key?{token:key}:{ok:false});}
 if(!room.snapshot(token))return send(401,{ok:false});
 if(req.url==='/move'){const ok=room.queue(token,body);return send(ok?200:409,{ok});}
 if(req.url==='/state')return send(200,room.snapshot(token));
 if(req.url==='/leave')return send(200,{ok:room.leave(token)});
 return send(404,{ok:false});
 }catch{return send(400,{ok:false});}});return {server,room};}
if(process.argv[1]&&import.meta.url===new URL('file://'+process.argv[1]).href){const {server,room}=createCoopServer();const timer=setInterval(()=>room.advance(),50);server.on('close',()=>clearInterval(timer));server.listen(8791,'127.0.0.1',()=>console.log('Ashgrove co-op movement lab on loopback port 8791'));}
