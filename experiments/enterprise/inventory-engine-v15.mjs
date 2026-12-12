// Strict unquoted ASCII CSV subset, local only; no network or write access.
export function parse(text){
 if(typeof text!=='string'||text.length>100000)throw Error('Input limit');
 const lines=text.replace(/\r\n/g,'\n').split('\n');if(lines.at(-1)==='')lines.pop();
 if(lines.shift()!=='product,serial,location'||lines.length>2000)throw Error('Header or row limit');
 return lines.map(line=>{const p=line.split(',');if(p.length!==3||p.some(x=>!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(x)))throw Error('Invalid row');return p});
}
function index(rows){const m=new Map();for(const [p,s,l] of rows){const k=p+'|'+s;if(!m.has(k))m.set(k,[]);m.get(k).push(l)}return m}
export function reconcile(expected,observed,covered){
 const a=index(expected),b=index(observed),c=new Set(covered),rows=[];
 for(const k of [...new Set([...a.keys(),...b.keys()])].sort()){
  const e=(a.get(k)||[]).sort(),o=(b.get(k)||[]).sort(),[product,serial]=k.split('|');
  const status=e.length>1||o.length>1?'duplicate_review':!e.length?'unexpected':!o.length?(c.has(e[0])?'not_found_in_counted_location':'not_counted'):e[0]===o[0]?'matched':'wrong_location';
  rows.push({product,serial,expected:e,observed:o,status,adjustment_allowed:false});
 }return rows;
}
export function report(e,a,b,meta){
 if(!meta||!meta.first||!meta.second)throw Error('Metadata required');
 const [x,y]=[meta.first,meta.second];
 for(const m of [x,y]){
  if(['snapshot','session','counter'].some(k=>typeof m[k]!=='string'||!m[k].trim())||!Array.isArray(m.covered)||m.covered.length>2000||m.covered.some(k=>typeof k!=='string'||!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(k)))throw Error('Invalid metadata');
 }
 if(x.snapshot!==y.snapshot||x.counter===y.counter||x.session===y.session)return {status:'review_independence',rows:[]};
 const A=reconcile(parse(e),parse(a),x.covered),B=reconcile(parse(e),parse(b),y.covered),key=r=>r.product+'|'+r.serial,am=new Map(A.map(r=>[key(r),r])),bm=new Map(B.map(r=>[key(r),r]));
 const rows=[...new Set([...am.keys(),...bm.keys()])].sort().map(k=>{
  const i=am.get(k),j=bm.get(k),[product,serial]=k.split('|');
  const locations=[...(i||j).expected,...(i?.observed||[]),...(j?.observed||[])];
  const agrees=!!(i&&j&&i.status===j.status&&i.status!=='duplicate_review'&&JSON.stringify(i.observed)===JSON.stringify(j.observed)&&locations.every(l=>x.covered.includes(l)&&y.covered.includes(l)));
  return {product,serial,first:i?.status||'unlisted',second:j?.status||'unlisted',recount_agrees:agrees,adjustment_allowed:false};
 });return {status:'review_only',rows};
}
