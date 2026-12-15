// A bounded evidence reviewer: accept a proposed affine recurrence only when
// independent held transitions support it. No persistent learning or authority.
export function reviewRecurrence(coefficients,train,held){
 if(!Array.isArray(coefficients)||coefficients.length!==3||!coefficients.every(Number.isSafeInteger)||!Array.isArray(train)||!Array.isArray(held)||train.length<3||held.length<3||train.length>128||held.length>128)return null;
 const keys=new Set(),valid=r=>r&&typeof r.id==='string'&&r.id.length<=80&&Array.isArray(r.values)&&r.values.length>=4&&r.values.length<=32&&r.values.every(Number.isSafeInteger);
 for(const r of [...train,...held]){if(!valid(r)||keys.has(r.id))return null;keys.add(r.id)}
 const input=new Set(train.map(r=>JSON.stringify(r.values.slice(0,2))));if(held.some(r=>input.has(JSON.stringify(r.values.slice(0,2)))))return null;
 const [a,b,c]=coefficients;let n=0,exact=0;
 for(const r of held)for(let i=2;i<r.values.length;i++){const y=a*r.values[i-1]+b*r.values[i-2]+c;if(!Number.isSafeInteger(y))return null;n++;exact+=Number(y===r.values[i])}
 return Object.freeze({status:exact===n?'review-supported':'abstain',n,exact,authority:false,ingestion:false})
}
