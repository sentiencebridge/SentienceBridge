// Compare original and independently assigned recounts. No inventory mutation.
const id=x=>typeof x==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(x);
export function reviewRecounts(assigned,original,recount){
 if(!Array.isArray(assigned)||assigned.length>16000||!Array.isArray(original)||original.length>16000||!Array.isArray(recount)||recount.length>16000)throw Error('bounds');
 const key=r=>JSON.stringify([r.warehouse,r.location]);const tasks=new Map();for(const a of assigned){if(!a||![a.warehouse,a.location].every(id)||tasks.has(key(a))||a.counter!==null&&!id(a.counter))throw Error('assignment');tasks.set(key(a),a);}
 function groups(rows,second){const m=new Map();for(const r of rows){if(!r||![r.warehouse,r.location,r.product,r.serial,r.counter].every(id))throw Error('row');const k=key(r),a=tasks.get(k);if(!a||second&&a.counter!==r.counter||!second&&a.counter===r.counter)throw Error('counter');const g=m.get(k)??new Map(),s=JSON.stringify([r.product,r.serial]);g.set(s,(g.get(s)??0)+1);m.set(k,g);}return m;}
 const a=groups(original,false),b=groups(recount,true);
 return [...tasks].map(([k,t])=>{const x=a.get(k),y=b.get(k);const same=x&&y&&x.size===y.size&&[...x].every(([s,n])=>y.get(s)===n);return {warehouse:t.warehouse,location:t.location,status:!x||!y?'pending':same?'matched':'discrepancy_review',adjustment_allowed:false};});
}