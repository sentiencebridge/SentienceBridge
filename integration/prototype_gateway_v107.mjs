// Isolated prototype only. No service-role key, no production writes.
const ASSETS=new Set(['manifest.json','explicit.onnx','context.onnx','voice.onnx','explain.onnx','snapshot.json','direction.onnx','direction.json','uncertainty.onnx','uncertainty.json']);
const MAX=16*1024*1024;
export function prototypeGateway({getUser,readPrivate,ownerId,origin,allowLoopback=false}){
 if(typeof ownerId!=='string'||!/^[0-9a-f-]{36}$/i.test(ownerId)||typeof origin!=='string'||!(origin.startsWith('https://')||allowLoopback&&/^http:\/\/127\.0\.0\.1:\d+$/.test(origin)))throw Error('configuration');
 const headers={'Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff','Vary':'Origin','Access-Control-Allow-Origin':origin,'Access-Control-Allow-Headers':'authorization, apikey, content-type','Access-Control-Allow-Methods':'POST, OPTIONS'};
 const reply=(status,body)=>new Response(body==null?null:JSON.stringify(body),{status,headers:{...headers,'Content-Type':'application/json'}});
 async function authorized(token){try{const u=await getUser(token);return u?.id===ownerId&&!!u.email_confirmed_at&&u.is_anonymous!==true;}catch{return false;}}
 return async req=>{
  if(req.headers.get('origin')!==origin)return reply(403,{error:'Unavailable'});
  if(req.method==='OPTIONS')return reply(204,null);
  if(req.method!=='POST')return reply(405,{error:'Unavailable'});
  const token=/^Bearer ([^\s]+)$/.exec(req.headers.get('authorization')||'')?.[1];
  if(!token||!await authorized(token))return reply(403,{error:'Unavailable'});
  let input;try{const reader=req.body?.getReader();if(!reader)throw Error();let n=0,raw='';const decoder=new TextDecoder('utf-8',{fatal:true});try{for(;;){const {done,value}=await reader.read();if(done)break;n+=value.length;if(n>512)throw Error();raw+=decoder.decode(value,{stream:true});}raw+=decoder.decode();}finally{await reader.cancel().catch(()=>{});}input=JSON.parse(raw);}catch{return reply(400,{error:'Invalid request'});}
  if(input?.op==='authorize'&&Object.keys(input).length===1)return reply(200,{authorized:true,authority:false});
  if(!input||Object.keys(input).length!==3||input.op!=='asset'||typeof input.release!=='string'||!/^[a-f0-9]{64}$/.test(input.release)||!ASSETS.has(input.name))return reply(400,{error:'Invalid request'});
  try{
   const bytes=await readPrivate(token,input.release+'/'+input.name);
   if(!(bytes instanceof Uint8Array)||!bytes.length||bytes.length>MAX)return reply(404,{error:'Unavailable'});
   if(!await authorized(token))return reply(403,{error:'Unavailable'});
   return new Response(bytes,{status:200,headers:{...headers,'Content-Type':'application/octet-stream'}});
  }catch{return reply(404,{error:'Unavailable'});}
 };
}
