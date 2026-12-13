// Live owner evidence boundary: source claims remain claims, not calibrated decision records.
// Caller supplies an already authenticated owner session; no elevated key or automatic sign-in.
export function verifySourceClaims(report,state){
 if(!report||!Array.isArray(report.paths)||report.paths.length>10||!Array.isArray(state?.memory))return null;
 const paths=[];
 for(const p of report.paths){
  if(!p||!Array.isArray(p.relation)||!Array.isArray(p.evidence)||p.relation.length!==p.evidence.length||p.evidence.length<1||p.evidence.length>2)return null;
  for(const e of p.evidence){
   if(!Number.isSafeInteger(e?.memoryIndex)||e.memoryIndex<0||e.memoryIndex>=100||typeof e.quote!=='string'||!e.quote.length||e.quote.length>4000)return null;
   const m=state.memory[e.memoryIndex];if(typeof m?.text!=='string'||!m.text.slice(0,4000).includes(e.quote)||(m.source??null)!==(e.source??null))return null;
  }
  paths.push(structuredClone(p));
 }
 return {schema:'owner.source.claims.v95',paths,authority:false,verified:'quote_and_source_match_only',decision:null};
}
export async function readOwnerClaims({base,publishableKey,getToken,authorize,start,end,fetcher=fetch}){
 if(new URL(base).protocol!=='https:'||typeof start!=='string'||typeof end!=='string'||!start.trim()||!end.trim()||start.length>80||end.length>80)return null;
 try{
  if(!await authorize())return null;const token=await getToken();if(typeof token!=='string'||!token)return null;
  const req=async(path,data)=>{const r=await fetcher(new URL(path,base),{method:'POST',headers:{apikey:publishableKey,Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify(data),cache:'no-store',redirect:'error',signal:AbortSignal.timeout(10000)});if(!r.ok)throw Error();const reader=r.body?.getReader();if(!reader)throw Error();let n=0;const decoder=new TextDecoder('utf-8',{fatal:true});let text='';try{for(;;){const {done,value}=await reader.read();if(done)break;n+=value.length;if(n>1024*1024)throw Error();text+=decoder.decode(value,{stream:true});}text+=decoder.decode();}finally{await reader.cancel().catch(()=>{});}return JSON.parse(text);};
  const report=await req('/functions/v1/cognitive-owner-evidence',{start,end}),state=await req('/rest/v1/rpc/cognitive_owner_memory',{});
  if(await getToken()!==token||!await authorize())return null;
  return verifySourceClaims(report,state);
 }catch{return null;}
}
