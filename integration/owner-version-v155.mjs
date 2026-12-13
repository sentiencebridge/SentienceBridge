import {boundedAthena} from './owner-rate-v154.mjs';
// Version-pinned, owner-only adapter. No product scope, persistent write, or training.
export const ATHENA_VERSION='athena-omega-v1';
export function versionedAthena(config,limits){
 const a=boundedAthena(config,limits);
 return Object.freeze({start:a.start,revoke:a.revoke,async invoke(credential,id,request){
 if(!request||Object.getPrototypeOf(request)!==Object.prototype||Object.keys(request).sort().join(',')!=='input,operation,version'||request.version!==ATHENA_VERSION)return null;
 return a.invoke(credential,id,{operation:request.operation,input:request.input});
 }});
}