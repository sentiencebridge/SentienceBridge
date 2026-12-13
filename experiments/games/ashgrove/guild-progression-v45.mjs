import {CONTRACTS,previewContract} from './guild-contracts-v44.mjs';
// Offline progression ledger candidate, separate from existing character save.
export function validLedger(ledger){return Array.isArray(ledger)&&ledger.length<=CONTRACTS.length&&new Set(ledger).size===ledger.length&&ledger.every(x=>CONTRACTS.some(c=>c.id===x));}
export function claim(s,ledger,id){if(!validLedger(ledger)||ledger.includes(id))return null;const p=previewContract(s,id);if(!p?.ready||!Number.isSafeInteger(s.player.gold)||s.player.gold<0||s.player.gold>1e8-p.rewardPreview)return null;return {ledger:[...ledger,id],gold:s.player.gold+p.rewardPreview,authority:false};}
