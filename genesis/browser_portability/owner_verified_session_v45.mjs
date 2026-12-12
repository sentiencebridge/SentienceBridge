import {verifiedSession} from './verified_session_v44.mjs';
// Staged owner-controller adapter. The controller is responsible for actual authentication.
export function ownerVerifiedSession(controller,subtle=globalThis.crypto?.subtle){
 const inner=verifiedSession(controller,subtle);let epoch=0,closed=false;
 async function select(context,digest){if(closed)throw Error('Closed');const v=++epoch;inner.clear();if(!await controller.revalidate()||closed||v!==epoch)throw Error('Session unavailable');await inner.select(context,digest);if(!await controller.revalidate()||closed||v!==epoch){if(v===epoch)inner.clear();throw Error('Session unavailable');}}
 async function ask(q){const v=epoch;if(closed||!await controller.revalidate()||v!==epoch)throw Error('Session unavailable');const r=await inner.ask(q);if(closed||v!==epoch||!await controller.revalidate()||closed||v!==epoch)throw Error('Session unavailable');return r;}
 function clear(){epoch++;inner.clear();}function close(){if(closed)return;closed=true;epoch++;inner.close();}
 return {select,ask,clear,close};
}
