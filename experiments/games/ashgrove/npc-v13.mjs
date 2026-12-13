import {npcReplyV11} from './npc-v11.mjs';
// Bounded contextual repeat; only after a verified answer, same quest snapshot and expedition.
// This is a deterministic dialogue adapter, not newly trained NPC language.
export function createDialogue(){
 let previous=null;
 return Object.freeze({
 reset(){previous=null;},
 async ask(ort,model,state,question,epoch){
  if(!state||typeof question!=='string'||!Number.isSafeInteger(epoch)||question.length>120)return null;
  const q=question.toLowerCase().trim().replace(/[?!.]$/,'');
  const key=JSON.stringify([epoch,state.name,state.state,state.kills]);
  const repeat=['repeat that','say that again','what was that'].includes(q);
  if(repeat&&previous?.key!==key)return null;
  const resolved=repeat?previous.question:q;
  const out=await npcReplyV11(ort,model,state,resolved);
  if(out)previous={key,question:resolved};else previous=null;
  return out;
 }
 });
}
export {openNpc} from './npc-v11.mjs';
