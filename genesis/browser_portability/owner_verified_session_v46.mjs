import {verifiedSession} from './verified_session_v44.mjs';
// Fail closed on owner authorization failure, including a transient auth exception.
export function ownerVerifiedSession(controller,subtle=globalThis.crypto?.subtle){
 const inner=verifiedSession(controller,subtle);let epoch=0,closed=false;
 function clear(){epoch++;inner.clear();}
 async function auth(v){let ok=false;try{ok=await controller.revalidate()===true;}catch{}if(closed||v!==epoch)throw Error('Session unavailable');if(!ok){clear();throw Error('Session unavailable');}}
 async function select(context,digest){if(closed)throw Error('Closed');clear();const v=epoch;await auth(v);await inner.select(context,digest);await auth(v);}
 async function ask(q){const v=epoch;await auth(v);const r=await inner.ask(q);await auth(v);return r;}
 function close(){if(closed)return;closed=true;epoch++;inner.close();}
 return {select,ask,clear,close};
}
