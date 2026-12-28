// Staged wrapper: bind asynchronous answer to the current trusted snapshot digest.
export function snapshotSession(controller){
 let current=null,epoch=0,closed=false;
 function select(snapshot){if(closed||!snapshot||typeof snapshot.digest!=='string'||!/^[0-9a-f]{64}$/.test(snapshot.digest)||typeof snapshot.context!=='string'||snapshot.context.length>16000)throw Error('Invalid snapshot');epoch++;current={digest:snapshot.digest,context:snapshot.context};}
 async function ask(q){if(closed||!current)throw Error('Snapshot unavailable');const v=epoch,s=current;const result=await controller.ask(s.context,q);if(closed||v!==epoch)throw Error('Snapshot changed');return {answer:result.answer,verified:false,snapshot_digest:s.digest};}
 function clear(){epoch++;current=null;}
 function close(){closed=true;clear();controller.close();}
 return {select,ask,clear,close};
}
