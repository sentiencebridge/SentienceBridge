// Review-only assignment of an independent counter for each warehouse location.
const id=x=>typeof x==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(x);
export function assignRecounts(rows,counters){
 if(!Array.isArray(rows)||rows.length>16000||!Array.isArray(counters)||counters.length>128)throw Error('bounds');
 const people=new Map();for(const c of counters){if(!c||!id(c.id)||people.has(c.id)||!Array.isArray(c.warehouses)||c.warehouses.length>128||c.warehouses.some(x=>!id(x)))throw Error('counter');people.set(c.id,{...c,load:0});}
 const groups=new Map();for(const r of rows){if(!r||![r.warehouse,r.location,r.firstCounter].every(id))throw Error('row');const key=JSON.stringify([r.warehouse,r.location]);const g=groups.get(key)??{warehouse:r.warehouse,location:r.location,excluded:new Set(),count:0};g.excluded.add(r.firstCounter);g.count++;groups.set(key,g);}
 return [...groups.values()].sort((a,b)=>a.warehouse.localeCompare(b.warehouse)||a.location.localeCompare(b.location)).map(g=>{const candidates=[...people.values()].filter(c=>c.warehouses.includes(g.warehouse)&&!g.excluded.has(c.id)).sort((a,b)=>a.load-b.load||a.id.localeCompare(b.id));const c=candidates[0];if(c)c.load+=g.count;return {warehouse:g.warehouse,location:g.location,rows:g.count,counter:c?.id??null,status:c?'assigned':'needs_independent_counter',adjustment_allowed:false};});
}