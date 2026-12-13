// V51: product-owned, versioned, optional Omega presentation interface.
// No owner credentials, no core writes, no raw memory supplied to inference.
import {dialogueController} from './dialogue-epoch-v50.mjs';
import {observe} from './npc-observation-v46.mjs';
export const OMEGA_DIALOGUE_VERSION='omega-dialogue-v1';
const personalities=Object.freeze({merchant:'warm and practical',guard:'direct and vigilant',scholar:'curious and thoughtful'});
const validId=x=>typeof x==='string'&&/^[a-zA-Z0-9_-]{1,64}$/.test(x);
export function createNpcDialogue(profiles,provider=null){
 if(!Array.isArray(profiles)||profiles.length>64)throw Error('profiles');
 const npcs=new Map(),presentation=dialogueController();
 for(const p of profiles){if(!p||!validId(p.id)||!Object.hasOwn(personalities,p.role)||npcs.has(p.id))throw Error('profile');npcs.set(p.id,{role:p.role,history:[]});}
 const enabled=provider?.version===OMEGA_DIALOGUE_VERSION&&typeof provider.infer==='function';
 return Object.freeze({
  observe(id,kind,tick){const n=npcs.get(id);if(!n)throw Error('npc');n.history=observe(n.history,{actor:id,kind,tick});},
  cancel(){presentation.cancel();},
  async interact(id,now,world,ms=1500){const n=npcs.get(id);if(!n||!Number.isSafeInteger(now)||now<0)throw Error('npc');
   const safeWorld={inCombat:world?.inCombat===true,questAvailable:world?.questAvailable===true,shopOpen:world?.shopOpen===true};
   const result=await presentation.request(n.history,id,now,safeWorld,enabled?(request,signal)=>provider.infer(Object.freeze({version:OMEGA_DIALOGUE_VERSION,operation:'dialogue',input:request.input,personality:personalities[n.role]}),signal):null,ms);
   if(!result)return null;
   return Object.freeze({...result,role:n.role,training_allowed:false});
  }
 });
}
