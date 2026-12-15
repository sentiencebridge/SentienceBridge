// Experimental adapter for existing owner-only Edge Function. No credentials or production calls in tests.
export function ownerChatTransport(client,ownerId){
 if(typeof ownerId!=='string'||!ownerId||typeof client?.auth?.getUser!=='function'||typeof client?.functions?.invoke!=='function')throw Error('configuration');
 let dead=false,epoch=0,busy=false;
 async function allowed(){try{const {data,error}=await client.auth.getUser();return !dead&&!error&&data?.user?.id===ownerId&&typeof data.user.email_confirmed_at==='string'&&!!data.user.email_confirmed_at.trim()}catch{return false}}
 async function invoke(req){
  if(dead||busy||req?.version!=='athena-omega-v1'||req.operation!=='dialogue'||typeof req.input!=='string'||!req.input.trim()||req.input.length>1000)return null;
  busy=true;const id=epoch;
  try{if(!await allowed()||id!==epoch)return null;
   const {data,error}=await client.functions.invoke('cognitive-owner-chat',{body:{question:req.input.trim(),context:{terms:[]}}});
   if(id!==epoch||!await allowed()||id!==epoch||error||typeof data?.answer!=='string'||data.answer.length>4000)return null;
   return data.answer;
  }catch{return null}finally{busy=false}
 }
 return Object.freeze({invoke,revoke(){dead=true;epoch++}});
}
