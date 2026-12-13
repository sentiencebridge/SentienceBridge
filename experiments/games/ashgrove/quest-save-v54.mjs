import {dist,LANDMARKS} from './engine-v41.mjs';
const ids=['grove','survey','artisan'],reward=[10,20,25],ready=[s=>s.npc.quest==='complete',s=>LANDMARKS.every(l=>s.discoveries.includes(l.id)),s=>s.player.gear>=2];
// Atomic local state + quest ledger snapshot. Existing engine save schema stays untouched.
export function questProgress(state,ledger=[]){
 if(!Array.isArray(ledger)||ledger.length>ids.length||ledger.some((x,i)=>x!==ids[i]))throw Error('ledger');
 let claimed=ledger.slice();
 return Object.freeze({status(){return ids.map((id,i)=>({id,ready:ready[i](state),claimed:i<claimed.length,unlocked:i<=claimed.length}));},claim(id){const i=claimed.length;if(ids[i]!==id||state.ended||state.arena||dist(state.player,state.npc)>=3||!ready[i](state)||!Number.isSafeInteger(state.player.gold)||state.player.gold<0||state.player.gold>1e8-reward[i])return false;state.player.gold+=reward[i];claimed.push(id);return true;},save(){return {version:54,ledger:claimed.slice(),state:structuredClone(state)};}});
}