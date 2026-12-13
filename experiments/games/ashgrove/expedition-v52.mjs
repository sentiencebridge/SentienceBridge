import {fresh,explore,interact,attack,claimBounty,profession,dist} from './engine-v41.mjs';
import {claim,validLedger} from './guild-progression-v45.mjs';
import {createNpcDialogue} from './npc-omega-v51.mjs';
// Local gameplay coordinator; optional AI output is presentation only, never state authority.
export function expedition(seed=17,provider=null){
 const state=fresh(seed),dialogue=createNpcDialogue([{id:'mira',role:'merchant'},{id:'guard',role:'guard'},{id:'sage',role:'scholar'}],provider);
 let ledger=[];
 return Object.freeze({state,explore:()=>explore(state),attack:()=>attack(state),profession:action=>profession(state,action),
 quest(){const before=state.npc.quest,ok=interact(state);if(ok&&state.npc.quest!==before)dialogue.observe('mira','quest',Math.floor(state.time*10));return ok;},
 bounty:id=>claimBounty(state,id),
 guild(id){const r=claim(state,ledger,id);if(!r)return false;ledger=r.ledger;state.player.gold=r.gold;return true;},
 ledger:()=>ledger.slice(),
 async talk(id){const nearby=id==='mira'?dist(state.player,state.npc)<3:id==='guard'?dist(state.player,state.camp)<3:id==='sage'?dist(state.player,state.garden)<3:false;if(!nearby||state.ended)return null;return dialogue.interact(id,Math.floor(state.time*10),{inCombat:state.enemies.some(e=>e.hp>0&&dist(e,state.player)<3),questAvailable:id==='mira'&&state.npc.quest==='unstarted',shopOpen:id==='mira'});}});
}