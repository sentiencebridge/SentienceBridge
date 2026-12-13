import {sessionLease} from './session-lease-v147.mjs';
import {boundedTurn} from './athena-inference-guard-v146.mjs';
// Candidate only; caller identity must be authenticated independently.
export function createLeaseGuard(options={}){const lease=sessionLease(options),active=new Map();return Object.freeze({start:id=>!active.has(id)&&lease.start(id),revoke(id){active.get(id)?.close();return lease.revoke(id);},async turn(id,infer){if(active.has(id)||!lease.check(id,{activity:true}))return null;const guard=boundedTurn({check:async()=>lease.check(id),inferenceMs:options.inferenceMs??15000});active.set(id,guard);try{return await guard.run(infer);}finally{active.delete(id);}}});}
