// V43: alternate checkpoint slot; read-only validation, explicit recovery, no multiplayer authority.
import {valid} from './character-save-v42.mjs';
const primary='ashgrove-character-v42',backup='ashgrove-character-v43-backup';
function parse(raw){try{if(typeof raw!=='string'||raw.length>64000)return null;const p=JSON.parse(raw);return p.version===42&&valid(p.state)?p.state:null;}catch{return null;}}
export function resilientSlot(storage){return {
 save(state){try{if(!valid(state))return false;const raw=JSON.stringify({version:42,state});if(raw.length>64000)return false;const old=storage.getItem(primary);if(parse(old))storage.setItem(backup,old);storage.setItem(primary,raw);return true;}catch{return false;}},
 load(){try{return parse(storage.getItem(primary));}catch{return null;}},
 recover(){try{return parse(storage.getItem(backup));}catch{return null;}},
 clear(){try{storage.removeItem(backup);storage.removeItem(primary);return true;}catch{return false;}}
};}
