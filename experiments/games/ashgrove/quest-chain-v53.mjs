import {dist,LANDMARKS} from './engine-v41.mjs';
// Local quest chain uses actual expedition state. No neural authority over rewards.
const quests=Object.freeze([{id:'grove',requires:null,goal:s=>s.npc.quest==='complete',reward:10},{id:'survey',requires:'grove',goal:s=>LANDMARKS.every(l=>s.discoveries.includes(l.id)),reward:20},{id:'artisan',requires:'survey',goal:s=>s.player.gear>=2,reward:25}]);
export function questChain(state){
 let claimed=[];
 return Object.freeze({status(){return quests.map(q=>({id:q.id,unlocked:!q.requires||claimed.includes(q.requires),ready:q.goal(state),claimed:claimed.includes(q.id),reward:q.reward}));},
 claim(id){const q=quests.find(x=>x.id===id);if(!q||state.ended||state.arena||dist(state.player,state.npc)>=3||claimed.includes(id)||q.requires&&!claimed.includes(q.requires)||!q.goal(state)||!Number.isSafeInteger(state.player.gold)||state.player.gold<0||state.player.gold>1e8-q.reward)return false;claimed.push(id);state.player.gold+=q.reward;return true;},
 snapshot(){return claimed.slice();}});
}