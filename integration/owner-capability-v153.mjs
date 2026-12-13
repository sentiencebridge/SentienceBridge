// Owner-only capability; credentials stay within the trusted server adapter.
import {ownerInterface} from './owner-scope-v150.mjs';
const ops=new Set(['dialogue','reason']);
export function createAthena({authenticate,owner,infer,options={}}){
 if(typeof infer!=='function')throw Error('inference');
 const api=ownerInterface(authenticate,owner,options);
 return Object.freeze({start:(credential,id)=>api.start(credential,id),revoke:(credential,id)=>api.revoke(credential,id),
 async invoke(credential,id,request){
 if(!request||Object.getPrototypeOf(request)!==Object.prototype||Object.keys(request).sort().join(',')!=='input,operation'||!ops.has(request.operation)||typeof request.input!=='string'||!request.input.trim()||request.input.length>2048)return null;
 const job=Object.freeze({operation:request.operation,input:request.input,scope:'owner',writeMemory:false,train:false});
 return api.turn(credential,id,async()=>{const x=await infer(job);return typeof x==='string'&&x.length<=4096?x:null;});
 }});
}