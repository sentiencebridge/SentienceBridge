import {plan} from './npc-plan-v47.mjs';
// Game owns all state; optional read-only language callback cannot alter game state.
// Generated lines remain untrusted presentation text, not instructions.
const lines={seek_safety:'Get to safety!',offer_quest:'I have a task for you.',welcome_returning_customer:'Welcome back to my shop.',welcome_back:'Good to see you again.',introduce:'Greetings, traveler.'};
export async function dialogue(history,actor,now,world,infer){const intent=plan(history,actor,now,world),fallback=lines[intent];if(typeof infer!=='function')return {intent,text:fallback,generated:false};try{const result=await infer(Object.freeze({operation:'dialogue',input:'Write one short fantasy greeting for intent: '+intent}));if(typeof result==='string'&&result.trim()&&result.length<=160&&!/[\u0000-\u001f\u007f]/u.test(result))return {intent,text:result,generated:true};}catch{}return {intent,text:fallback,generated:false};}
