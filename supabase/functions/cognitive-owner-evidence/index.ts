import { createClient } from "jsr:@supabase/supabase-js@2";
import { analyzeOwnerMemoryState } from "./cognitive-memory-adapter.mjs";
const headers={"content-type":"application/json","cache-control":"no-store","access-control-allow-origin":"https://sentiencebridge.org","access-control-allow-headers":"authorization,apikey,content-type,x-client-info","access-control-allow-methods":"POST,OPTIONS"};
const reply=(body:unknown,status=200)=>new Response(JSON.stringify(body),{status,headers});
Deno.serve(async(req)=>{
 if(req.method==="OPTIONS")return new Response(null,{headers});
 if(req.method!=="POST")return reply({error:"Method not allowed"},405);
 const bearer=req.headers.get("authorization")||"";
 if(!/^Bearer\s+\S+$/i.test(bearer))return reply({error:"Authentication required"},401);
 const client=createClient(Deno.env.get("SUPABASE_URL")!,Deno.env.get("SUPABASE_ANON_KEY")!,{global:{headers:{Authorization:bearer}}});
 const {data:user,error:authError}=await client.auth.getUser(bearer.slice(7));
 if(authError||!user.user||!user.user.email_confirmed_at||user.user.email!=="contact@sentiencebridge.org")return reply({error:"Forbidden"},403);
 let payload:unknown;
 try{payload=await req.json()}catch{return reply({error:"Invalid JSON"},400)}
 const input=(payload&&typeof payload==="object")?payload as Record<string,unknown>:{};
 const start=typeof input.start==="string"?input.start.trim().slice(0,80):"";
 const end=typeof input.end==="string"?input.end.trim().slice(0,80):"";
 if(!start||!end)return reply({error:"Start and end concepts required"},400);
 const {data:state,error}=await client.rpc("cognitive_owner_memory");
 if(error)return reply({error:"Memory unavailable"},503);
 const report=analyzeOwnerMemoryState(state,{start,end},{maxMemories:100});
 return reply({status:"experimental",start,end,graph:report.graph,paths:report.paths,workspace:report.workspace,contradictions:report.contradictions,uncertainty:report.uncertainty,legacyRetrievalUnchanged:true});
});
