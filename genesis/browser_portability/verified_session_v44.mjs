import {verifyContext} from './verified_snapshot_v43.mjs';import {snapshotSession} from './snapshot_session_v42.mjs';
// Only verified, current asynchronous selection can reach the session.
export function verifiedSession(controller,subtle=globalThis.crypto?.subtle){
 const inner=snapshotSession(controller);let epoch=0,closed=false;
 async function select(context,digest){if(closed)throw Error('Closed');const v=++epoch;inner.clear();const s=await verifyContext(context,digest,subtle);if(closed||v!==epoch)throw Error('Snapshot changed');inner.select(s);}
 function clear(){epoch++;inner.clear();}
 function close(){if(closed)return;closed=true;epoch++;inner.close();}
 return {select,ask:q=>inner.ask(q),clear,close};
}
