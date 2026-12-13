import {createAthena} from './owner-capability-v153.mjs';
// Bounded global in-flight owner requests. Reject overload without retaining credentials.
export function boundedAthena(config,{maxInFlight=2}={}){
 if(!Number.isSafeInteger(maxInFlight)||maxInFlight<1||maxInFlight>8)throw Error('limit');
 const a=createAthena(config);let active=0;
 async function guarded(fn){if(active>=maxInFlight)return null;active++;try{return await fn();}finally{active--;}}
 return Object.freeze({start:(c,id)=>guarded(()=>a.start(c,id)),revoke:(c,id)=>a.revoke(c,id),invoke:(c,id,r)=>guarded(()=>a.invoke(c,id,r))});
}