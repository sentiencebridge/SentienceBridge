import {strictReview} from './inventory-identity-v33.mjs';
import {parse} from './inventory-engine-v15.mjs';
function index(text){const m=new Map();for(const [p,s,l] of parse(text)){const k=p+'|'+s;if(!m.has(k))m.set(k,[]);m.get(k).push(l);}return m;}
export function evidenceReview(e,a,b,meta){const r=strictReview(e,a,b,meta);if(r.status!=='review_only')return r;
 const maps=[e,a,b].map(index);
 return {...r,rows:r.rows.map(row=>({...row,locations:Object.fromEntries(['expected','first','second'].map((name,i)=>[name,[...(maps[i].get(row.product+'|'+row.serial)||[])].sort()]))}))};
}
