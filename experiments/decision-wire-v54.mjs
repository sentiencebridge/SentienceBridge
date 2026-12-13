import {canonical} from './decision-snapshot-v49.mjs';
import {retainedHeads} from './decision-cas-v53.mjs';
// Boundary for transport: only canonical JSON text, then CAS against independently retained digest.
export function canonicalHeadStore(limit=64){
 const store=retainedHeads(limit);
 return {advance(text,trusted,expected){
  if(typeof text!=='string'||text.length>32768)return false;
  try{const parsed=JSON.parse(text);if(canonical(parsed)!==text)return false;return store.advance(parsed,trusted,expected);}catch{return false;}
 },current:id=>store.current(id)};
}
