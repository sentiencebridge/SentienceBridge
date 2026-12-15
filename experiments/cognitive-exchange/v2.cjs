// Synthetic CPU-only protocol and matched experiments. No network, production, private memory or execution authority.
console.log(JSON.stringify((function v2(){
const assert=(p,m)=>{if(!p)throw Error(m)};
const copy=x=>JSON.parse(JSON.stringify(x));
const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==="object"?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
const encode=x=>JSON.stringify(canonical(x));
const roles={Atlas:["observation","prediction"],PHI:["hypothesis"],Omega:["result"],Eden:["observation"],Genesis:["hypothesis"],Kronos:["observation"],Prometheus:["hypothesis"]};
let ledger=new Map();
function batch(source,records){
 assert(Object.hasOwn(roles,source)&&Array.isArray(records)&&records.length<=8,"source/budget");
 const next=new Map(ledger);
 for(const r of records){
 assert(r&&Object.keys(r).sort().join(",")==="confidence,id,kind,parents,source,statement","record schema");
 assert(r.source===source&&roles[source].includes(r.kind),"role");
 assert(typeof r.id==="string"&&/^[a-z0-9-]{1,48}$/.test(r.id),"id");
 const s=r.statement;
 assert(s&&Object.keys(s).sort().join(",")==="concept,relation,target"&&Object.values(s).every(v=>typeof v==="string"&&/^[a-z0-9-]{1,48}$/.test(v)),"typed statement");
 assert(Number.isFinite(r.confidence)&&r.confidence>=0&&r.confidence<=1,"confidence");
 assert(Array.isArray(r.parents)&&r.parents.length<=8&&new Set(r.parents).size===r.parents.length&&r.parents.every(p=>typeof p==="string"&&p!==r.id&&next.has(p)),"dependencies");
 if(r.kind!=="observation")assert(r.parents.length>0,"ungrounded");
 if(next.has(r.id))assert(encode(next.get(r.id))===encode(r),"conflict");
 else {assert(next.size<64,"capacity");next.set(r.id,copy(r))}
 }
 ledger=next;
}
const obs={id:"a",source:"Atlas",kind:"observation",statement:{concept:"seed",relation:"has",target:"leaf"},confidence:.7,parents:[]};
const hyp={id:"b",source:"PHI",kind:"hypothesis",statement:{concept:"seed",relation:"predicts",target:"growth"},confidence:.6,parents:["a"]};
batch("Atlas",[obs]);batch("PHI",[hyp]);batch("Atlas",[{...obs,statement:{target:"leaf",relation:"has",concept:"seed"}}]);assert(ledger.size===2,"canonical duplicate");
let rejected=0;
for(const [src,rs] of [["PHI",[{...hyp,id:"c",parents:[]}]],["Atlas",[{...obs,id:"c",confidence:NaN}]],["Atlas",[{...obs,id:"c",source:"Eden"}]],["PHI",[{...hyp,id:"c",parents:["missing"]}]],["Atlas",[{...obs,id:"c"},{...obs,statement:{...obs.statement,target:"root"}}]],["Atlas",[{...obs,id:"c",statement:{...obs.statement,raw:"private"}}]],["Atlas",[{...obs,id:"c",kind:"result"}]]]){
 try{batch(src,rs)}catch{rejected++}
 assert(ledger.size===2&&!ledger.has("c"),"atomic rollback");
}
assert(rejected===7,"malformed records");
const views=copy([...ledger.values()]);views[0].statement.target="mutated";assert(ledger.get("a").statement.target==="leaf","copy isolation");
function rng(seed){let s=seed>>>0;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
const policies=["random","round_robin","uncertainty","weighted_uncertainty"],groups=["uniform","extreme","skewed"],rows=[];
for(const group of groups){
 const sums=Object.fromEntries(policies.map(p=>[p,{brier:0,expected:0}]));
 const n=256,budget=32;
 for(let seed=1;seed<=n;seed++){
  const r=rng(0x53c8a1+seed*7919+groups.indexOf(group)*8191);
  const truth=Array.from({length:8},()=>group==="extreme"?(r()<.5?.02+.16*r():.82+.16*r()):.05+.9*r());
  const weights=truth.map((_,i)=>group==="skewed"?(i<2?4:1):1),total=weights.reduce((a,b)=>a+b,0);
  const streams=truth.map(p=>Array.from({length:budget+32},()=>+(r()<p)));
  for(const policy of policies){
   const s=truth.map(()=>[1,1,0]),rand=rng(seed*12347+9943);
   for(let t=0;t<budget;t++){
    const score=([a,b],i)=>a*b/((a+b)**2*(a+b+1)*(a+b+1))*(policy==="weighted_uncertainty"?weights[i]:1);
    let j=policy==="random"?Math.floor(rand()*8):policy==="round_robin"?t%8:s.reduce((best,x,i)=>score(x,i)>score(s[best],best)?i:best,0);
    const a=s[j],y=streams[j][a[2]++];a[y?0:1]++;
   }
   assert(s.reduce((a,b)=>a+b[2],0)===budget,"matched budget");
   for(let i=0;i<8;i++){
    const [a,b]=s[i],p=a/(a+b),q=truth[i],w=weights[i]/total;
    sums[policy].expected+=w*(q*(1-p)**2+(1-q)*p*p)/n;
    sums[policy].brier+=w*streams[i].slice(budget).reduce((sum,y)=>sum+(p-y)**2,0)/32/n;
   }
  }
 }
 rows.push({group,episodes:n,queries:budget,scores:sums});
}
const replay=[];
for(const fraction of [0,.25,.5,.75]){
 let old=0,novel=0;
 for(let seed=1;seed<=64;seed++){
  const r=rng(seed*337+75757),theta=Array.from({length:4},()=>2*r()-1),w=[0,0,0,0];
  const examples=(task,n)=>Array.from({length:n},()=>{const x=Array.from({length:4},(_,i)=>i===3?(task?2*r()-1:0):2*r()-1);return [x,x.reduce((s,v,i)=>s+v*(theta[i]+(task&&i===0?.75:0)),0)]});
  const train0=examples(0,64),train1=examples(1,64),test0=examples(0,64),test1=examples(1,64);
  const step=([x,y])=>{const e=x.reduce((s,v,i)=>s+v*w[i],0)-y;x.forEach((v,i)=>w[i]-=.08*e*v)};
  for(let t=0;t<128;t++)step(train0[t%64]);
  for(let t=0;t<128;t++)step(t%4<4*fraction?train0[(t*13)%64]:train1[(t*13)%64]);
  const mse=xs=>xs.reduce((a,[x,y])=>a+(x.reduce((s,v,i)=>s+v*w[i],0)-y)**2,0)/xs.length;
  old+=mse(test0)/64;novel+=mse(test1)/64;
 }
 replay.push({fraction,old_mse:old,new_mse:novel,phase2_updates:128,seeds:64});
}
function gate(c,h){return {recommend:c.held<h.held&&c.old<=h.old+.01&&c.worst<=h.worst,authority:false,humanReview:true}}
assert(!gate({held:.1,old:.3,worst:.2},{held:.2,old:.1,worst:.3}).recommend,"retention gate");
assert(!gate({held:.1,old:.1,worst:.4},{held:.2,old:.1,worst:.3}).recommend,"worst group gate");
assert(gate({held:.1,old:.1,worst:.2},{held:.2,old:.1,worst:.3}).recommend,"valid proposal");
return {protocol:"cognitive-exchange-v2",scope:"synthetic typed protocol; local trusted caller is a fixture, not identity authentication; no model integration",exchange:{accepted:ledger.size,rejected,atomic_rollback:true},curiosity:rows,replay,selection:{human_review:true,authority:false}};
})(),null,2));
