// Local-only character profile; no server authority or anti-cheat claims.
import {fresh,CLASSES,WEAPONS,STYLES,level,validTalents} from './engine-combat-v73.mjs';
export const KEY='ashgrove-character-v42';
const integer=(x,max)=>Number.isSafeInteger(x)&&x>=0&&x<=max;
const record=x=>x!==null&&typeof x==='object'&&!Array.isArray(x);
const template=fresh().player;
export function validateProfile(v){
 if(!record(v)||v.version!==1||!record(v.xp)||!record(v.weapons)||!record(v.refinements))return null;
 if(v.classId!==null&&(typeof v.classId!=='string'||!Object.hasOwn(CLASSES,v.classId)))return null;
 if(typeof v.style!=='string'||!Object.hasOwn(STYLES,v.style)||!integer(v.gold,1000000)||!integer(v.gear,5))return null;
 const xp={};for(const k of Object.keys(template.xp)){if(!integer(v.xp[k],10000000))return null;xp[k]=v.xp[k];}
 const weapons={};for(const k of Object.keys(STYLES)){const id=v.weapons[k];if(typeof id!=='string'||!Object.hasOwn(WEAPONS,id)||WEAPONS[id].style!==k||level(xp[k])<WEAPONS[id].min)return null;weapons[k]=id;}
 const refinements={};for(const k of Object.keys(v.refinements)){if(!Object.hasOwn(WEAPONS,k)||!integer(v.refinements[k],3)||level(xp[k])<v.refinements[k]+1||level(xp.smithing)<v.refinements[k])return null;refinements[k]=v.refinements[k];}
 const rarity={};if(v.rarity!==undefined){if(!record(v.rarity))return null;for(const [k,n] of Object.entries(v.rarity)){if(!Object.hasOwn(WEAPONS,k)||!integer(n,3))return null;rarity[k]=n;}}
 const talents=v.talents??[];if(!validTalents(v.classId,talents))return null;
 return {version:1,classId:v.classId,style:v.style,gold:v.gold,gear:v.gear,xp,weapons,refinements,rarity,talents:[...talents]};
}
export function saveProfile(state,storage){
 if(!state?.player||state.arena)return false;
 const p=state.player,v=validateProfile({...p,version:1});if(!v)return false;
 try{storage.setItem(KEY,JSON.stringify(v));return true;}catch{return false;}
}
export function readProfile(storage){
 try{const raw=storage.getItem(KEY);return raw&&raw.length<=8192?validateProfile(JSON.parse(raw)):null;}catch{return null;}
}
export function resumeProfile(storage,seed=17){
 const v=readProfile(storage);if(!v||!Number.isSafeInteger(seed)||seed<0||seed>4294967295)return null;
 const s=fresh(seed);const {version,...p}=v;Object.assign(s.player,p);return s;
}
