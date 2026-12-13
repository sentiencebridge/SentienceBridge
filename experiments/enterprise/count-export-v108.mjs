import {parse} from './inventory-engine-v15.mjs';
export function exportCounts(chunks){if(!Array.isArray(chunks)||chunks.length>16)throw Error('limit');const rows=chunks.flatMap(parse);if(rows.length>16000)throw Error('limit');return {version:108,fields:['product','serial','location'],rows,adjustment_allowed:false};}
// Typed string rows for Excel adapters; duplicate sightings remain visible for recount.
export function exportWarehouseCounts(batches){
 if(!Array.isArray(batches)||batches.length>16)throw Error('limit');
 const rows=[],seen=new Map();
 for(const b of batches){if(!b||typeof b.warehouse!=='string'||!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(b.warehouse))throw Error('warehouse');for(const [product,serial,location] of parse(b.csv)){if(rows.length>=16000)throw Error('limit');const k=JSON.stringify([product,serial]);seen.set(k,(seen.get(k)||0)+1);rows.push([b.warehouse,product,serial,location]);}}
 return {version:109,fields:['warehouse','product','serial','location','review_status'],rows:rows.map(r=>[...r,seen.get(JSON.stringify(r.slice(1,3)))>1?'duplicate_review':'counted']),adjustment_allowed:false};
}
