// A bounded evidence reviewer: accept a proposed affine recurrence only when
// independent held transitions support it. No persistent learning or authority.
export function reviewRecurrence(coefficients,train,held){
 if(!Array.isArray(coefficients)||coefficients.length!==3||!coefficients.every(Number.isSafeInteger)||!Array.isArray(train)||!Array.isArray(held)||train.length<3||held.length<3||train.length>128||held.length>128)return null;
 const keys=new Set(),valid=r=>r&&typeof r.id==='string'&&r.id.length<=80&&Array.isArray(r.values)&&r.values.length>=4&&r.values.length<=32&&r.values.every(Number.isSafeInteger);
 for(const r of [...train,...held]){if(!valid(r)||keys.has(r.id))return null;keys.add(r.id)}
 const input=new Set();for(const r of [...train,...held]){const k=JSON.stringify(r.values.slice(0,2));if(input.has(k))return null;input.add(k)}
 // Require independently identifying training transitions, not a merely compatible rule.
 const rows=train.flatMap(r=>r.values.slice(2).map((_,i)=>[BigInt(r.values[i+1]),BigInt(r.values[i]),1n]));
 const det=(a,b,c)=>a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);
 const first=rows[0],second=rows.find(x=>x[0]!==first[0]||x[1]!==first[1]);
 if(!second||!rows.some(x=>det(first,second,x)!==0n))return Object.freeze({status:'abstain',reason:'underdetermined',authority:false,ingestion:false});
 const [a,b,c]=coefficients.map(BigInt);let n=0,exact=0;for(const r of train)for(let i=2;i<r.values.length;i++)if(a*BigInt(r.values[i-1])+b*BigInt(r.values[i-2])+c!==BigInt(r.values[i]))return null;
 for(const r of held)for(let i=2;i<r.values.length;i++){const y=a*BigInt(r.values[i-1])+b*BigInt(r.values[i-2])+c;n++;exact+=Number(y===BigInt(r.values[i]))}
 return Object.freeze({status:exact===n?'review-supported':'abstain',n,exact,authority:false,ingestion:false})
}

// Verify a bounded autonomous multi-step forecast using only the two initial values.
export function reviewRollout(coefficients,train,held){const result=reviewRecurrence(coefficients,train,held);if(!result||result.status!=='review-supported')return result;const [a,b,c]=coefficients.map(BigInt);let n=0,exact=0;for(const r of held){let x=BigInt(r.values[0]),y=BigInt(r.values[1]);for(let i=2;i<r.values.length;i++){const z=a*y+b*x+c;n++;exact+=Number(z===BigInt(r.values[i]));x=y;y=z;}}return Object.freeze({status:exact===n?'rollout-supported':'abstain',n,exact,authority:false,ingestion:false})}

// Independent future-only verification with a declared minimum horizon.
export function verifyHorizon(coefficients,train,held,horizon=16){if(!Number.isInteger(horizon)||horizon<2||horizon>30||!Array.isArray(held)||held.some(r=>!Array.isArray(r?.values)||r.values.length!==horizon+2))return null;const result=reviewRollout(coefficients,train,held);if(!result||result.status!=='rollout-supported')return result;return Object.freeze({...result,horizon,sequences:held.length})}

// Independent fixed-field verifier, separate from PHI's solver. No authority or ingestion.
export function reviewQuadratic97(coefficients,train,held){
 if(!Array.isArray(coefficients)||coefficients.length!==6||!coefficients.every(x=>Number.isInteger(x)&&x>=0&&x<97)||!Array.isArray(train)||!Array.isArray(held)||train.length<3||held.length<3||train.length>128||held.length>128)return null;
 const ids=new Set(),pairs=new Set(),mod=x=>((x%97)+97)%97;
 for(const row of [...train,...held]){if(!row||typeof row.id!=='string'||!row.id||ids.has(row.id)||!Array.isArray(row.values)||row.values.length!==18||!row.values.every(x=>Number.isInteger(x)&&x>=0&&x<97))return null;ids.add(row.id);const key=row.values.slice(0,2).join(',');if(pairs.has(key))return null;pairs.add(key)}
 const step=(a,b)=>mod([b,a,mod(a*b),mod(b*b),mod(a*a),1].reduce((s,x,i)=>s+x*coefficients[i],0));
 let n=0,exact=0;
 for(const row of train){let [a,b]=row.values;for(let i=2;i<18;i++){const y=step(a,b);if(y!==row.values[i])return null;a=b;b=y}}
 for(const row of held){let [a,b]=row.values;for(let i=2;i<18;i++){const y=step(a,b);n++;exact+=+(y===row.values[i]);a=b;b=y}}
 return Object.freeze({status:exact===n?'rollout-supported':'abstain',n,exact,modulus:97,authority:false,ingestion:false,scope:'specified rule verification, not unique identification'});
}

export function reviewCubic97(coefficients,train,held){
 if(!Array.isArray(coefficients)||coefficients.length!==10||!coefficients.every(x=>Number.isInteger(x)&&x>=0&&x<97)||!Array.isArray(train)||!Array.isArray(held)||train.length<3||held.length<3||train.length>128||held.length>128)return null;
 const ids=new Set(),pairs=new Set(),mod=x=>((x%97)+97)%97;
 for(const row of [...train,...held]){if(!row||typeof row.id!=='string'||!row.id||ids.has(row.id)||!Array.isArray(row.values)||row.values.length!==18||!row.values.every(x=>Number.isInteger(x)&&x>=0&&x<97))return null;ids.add(row.id);const key=row.values.slice(0,2).join(',');if(pairs.has(key))return null;pairs.add(key)}
 const step=(a,b)=>mod([b,a,mod(a*b),mod(b*b),mod(a*a),mod(b*b*a),mod(a*a*b),mod(b*b*b),mod(a*a*a),1].reduce((s,x,i)=>s+x*coefficients[i],0));
 let n=0,exact=0;
 for(const row of train){let [a,b]=row.values;for(let i=2;i<18;i++){const y=step(a,b);if(y!==row.values[i])return null;a=b;b=y}}
 for(const row of held){let [a,b]=row.values;for(let i=2;i<18;i++){const y=step(a,b);n++;exact+=+(y===row.values[i]);a=b;b=y}}
 return Object.freeze({status:exact===n?'rollout-supported':'abstain',n,exact,modulus:97,authority:false,ingestion:false,scope:'specified rule verification, not unique identification'});
}
