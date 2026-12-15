// Independently verify modular first differences, with a held trajectory after fitting.
// Review only. No persistent memory or authority.
export function reviewModular(train,held,m){
 if(!Number.isInteger(m)||m<2||m>101||![train,held].every(a=>Array.isArray(a)&&a.length>=3&&a.length<=32))return null;
 const starts=new Set(),ids=new Set();
 for(const row of [...train,...held]){
  if(typeof row?.id!=='string'||!row.id.trim()||row.id.length>80||ids.has(row.id)||
     !Array.isArray(row.values)||row.values.length<4||row.values.length>32||
     !Array.from(row.values).every(x=>Number.isInteger(x)&&x>=0&&x<m)||starts.has(row.values[0]))return null;
  ids.add(row.id);starts.add(row.values[0]);
 }
 const d=(train[0].values[1]-train[0].values[0]+m)%m;
 const check=row=>row.values.every((v,i)=>v===(row.values[0]+i*d)%m);
 if(!train.every(check))return null;
 const exact=held.filter(check).length;
 return Object.freeze({status:exact===held.length?'rollout-supported':'abstain',exact,n:held.length,
   delta:d,modulus:m,authority:false,ingestion:false});
}
