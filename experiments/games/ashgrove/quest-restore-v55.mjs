import {questProgress} from './quest-save-v54.mjs';
import {LANDMARKS} from './engine-v41.mjs';
// Validate bounded local snapshots before restoring quest ledger and state.
export function restoreQuest(snapshot){
 if(!snapshot||snapshot.version!==54||!Array.isArray(snapshot.ledger))throw Error('snapshot');
 const s=structuredClone(snapshot.state);
 if(!s||s.arena||!s.player||!s.npc||!Number.isSafeInteger(s.player.gold)||s.player.gold<0||s.player.gold>1e8||!Number.isFinite(s.player.x)||!Number.isFinite(s.player.z)||Math.abs(s.player.x)>28||Math.abs(s.player.z)>28||!Array.isArray(s.discoveries)||s.discoveries.length>LANDMARKS.length||new Set(s.discoveries).size!==s.discoveries.length||s.discoveries.some(id=>!LANDMARKS.some(l=>l.id===id)))throw Error('state');
 if(snapshot.ledger.includes('grove')&&s.npc.quest!=='complete'||snapshot.ledger.includes('survey')&&!LANDMARKS.every(l=>s.discoveries.includes(l.id))||snapshot.ledger.includes('artisan')&&!(s.player.gear>=2))throw Error('inconsistent ledger');
 return {state:s,quests:questProgress(s,snapshot.ledger)};
}