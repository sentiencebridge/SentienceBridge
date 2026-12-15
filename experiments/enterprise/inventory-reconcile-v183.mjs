import {parseCsv} from './inventory-review-v176.mjs';
// Exact product/serial keys. Ambiguous duplicates are flagged, never auto-resolved.
export function reconcile(expectedRaw,countedRaw){
 const expected=parseCsv(expectedRaw),counted=parseCsv(countedRaw),group=rows=>{const m=new Map();for(const r of rows){const k=JSON.stringify([r.product,r.serial]);if(!m.has(k))m.set(k,[]);m.get(k).push(r)}return m},a=group(expected),b=group(counted),issues=[];
 for(const k of new Set([...a.keys(),...b.keys()])){const x=a.get(k)??[],y=b.get(k)??[],[product,serial]=JSON.parse(k);let issue;
 if(x.length>1||y.length>1)issue='ambiguous duplicate';else if(!x.length)issue='unexpected count';else if(!y.length)issue='missing count';else if(x[0].location!==y[0].location)issue='location mismatch';else continue;
 issues.push(Object.freeze({product,serial,expected:x.map(r=>r.location).join(' | '),counted:y.map(r=>r.location).join(' | '),issue}))}
 return Object.freeze({expectedRaw,countedRaw,expectedN:expected.length,countedN:counted.length,issues:Object.freeze(issues),applied:false,authority:false})
}
export function summary(r,a,b){if(!r||r.expectedRaw!==a||r.countedRaw!==b||r.applied!==false||r.authority!==false)throw Error('Review required');const v=reconcile(a,b);if(JSON.stringify(v.issues)!==JSON.stringify(r.issues)||v.expectedN!==r.expectedN||v.countedN!==r.countedN)throw Error('Review mismatch');const categories={'ambiguous duplicate':0,'unexpected count':0,'missing count':0,'location mismatch':0};for(const x of v.issues)categories[x.issue]++;return Object.freeze({expected:v.expectedN,counted:v.countedN,discrepancies:v.issues.length,categories:Object.freeze(categories),authority:false,applied:false})}
const cell=v=>{let s=String(v);if(/^[=+\-@\s]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'};
export function exportReconciliation(r,a,b){if(!r||r.expectedRaw!==a||r.countedRaw!==b||r.applied!==false||r.authority!==false)throw Error('Inputs changed; review again');const verified=reconcile(a,b);if(JSON.stringify(r.issues)!==JSON.stringify(verified.issues)||r.expectedN!==verified.expectedN||r.countedN!==verified.countedN)throw Error('Review mismatch');return ['product,serial,expected,counted,issue',...verified.issues.map(x=>[x.product,x.serial,x.expected,x.counted,x.issue].map(cell).join(','))].join('\r\n')+'\r\n'}
export function mount(doc){const el=id=>doc.getElementById(id),a=el('expected'),b=el('counted'),table=el('results'),status=el('status'),download=el('download');let r=null;
 const invalidate=()=>{r=null;table.replaceChildren();download.disabled=true;status.textContent='Inputs changed; review again. No changes applied.'};
 for(const t of [a,b])t.addEventListener('input',invalidate);
 el('review').onclick=()=>{invalidate();try{r=reconcile(a.value,b.value);for(const x of r.issues){const tr=doc.createElement('tr');for(const k of ['product','serial','expected','counted','issue']){const td=doc.createElement('td');td.textContent=x[k];tr.append(td)}table.append(tr)}const totals=summary(r,a.value,b.value);status.textContent=totals.expected+' expected; '+totals.counted+' counted; '+totals.discrepancies+' discrepancies ('+Object.entries(totals.categories).map(([k,n])=>k+': '+n).join('; ')+'). No changes applied.';download.disabled=false}catch(e){status.textContent=e.message}};
 download.onclick=()=>{try{const csv=exportReconciliation(r,a.value,b.value),url=URL.createObjectURL(new Blob([csv],{type:'text/csv'})),link=doc.createElement('a');link.href=url;link.download='inventory-reconciliation.csv';link.click();URL.revokeObjectURL(url)}catch{invalidate()}}}

// Exact serial/product lookup in a previously reviewed receipt. Never mutates or resolves inventory.
export function lookupDiscrepancies(r,a,b,scan){summary(r,a,b);if(typeof scan!=='string'||scan.length>128||!scan.trim())return null;const key=scan.trim(),verified=reconcile(a,b);return Object.freeze({query:key,issues:Object.freeze(verified.issues.filter(x=>x.serial===key||x.product===key)),authority:false,applied:false})}

export function lookupBatch(r,a,b,scans){
 summary(r,a,b)
 if(!Array.isArray(scans)||!scans.length||scans.length>64||!Array.from(scans).every(s=>typeof s==='string'&&s.trim()&&s.length<=128))return null
 const keys=scans.map(s=>s.trim()),unique=[...new Set(keys)],issues=reconcile(a,b).issues
 return Object.freeze({duplicates:keys.length-unique.length,rows:Object.freeze(unique.map(key=>Object.freeze({key,issues:Object.freeze(issues.filter(x=>x.serial===key||x.product===key))}))),authority:false,applied:false})
}