import {npcReply as reply} from './npc-v10.mjs';
// Reject invalid state before any neural invocation, even for non-progress questions.
export function validNpcState(data,s){return !!s&&typeof s==='object'&&Array.isArray(data?.names)&&Array.isArray(data?.states)&&data.names.includes(s.name)&&data.states.includes(s.state)&&Number.isSafeInteger(s.kills)&&s.kills>=0;}
export async function npcReplyV11(ort,model,state,question){if(!validNpcState(model?.data,state)||typeof question!=='string'||question.length>120)return null;return reply(ort,model,state,question);}
export {openNpc} from './npc-v10.mjs';
