// CPU-only PHI V4 standalone experiment. Run: node experiments/phi/phi_v4_blind.cjs
console.log(JSON.stringify((function audit() {
  let state=731031;
  const rnd=n=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state%n;};
  const rules=[];
  for(let a=-2;a<=2;a++)for(let b=-2;b<=2;b++)for(let c=-3;c<=3;c++)rules.push([BigInt(a),BigInt(b),BigInt(c)]);
  const next=(r,x,y)=>r[0]*y+r[1]*x+r[2];
  function generate(r,x,y,n){let z=[x,y];while(z.length<n)z.push(next(r,z.at(-2),z.at(-1)));return z;}
  function predict(prefix,n){
    const fits=rules.filter(r=>prefix.slice(2).every((v,i)=>v===next(r,prefix[i],prefix[i+1])));
    if(!fits.length)return {status:"out_of_class"};
    const futures=new Set(fits.map(r=>generate(r,prefix.at(-2),prefix.at(-1),n+2).slice(2).join(",")));
    return futures.size===1?{status:"accepted",future:[...futures][0]}:{status:"ambiguous"};
  }
  const rows=[];
  for(const prefixLength of [2,4,6,8]){
    const r={prefixLength,n:1024,accepted:0,exact:0,ambiguous:0,out_of_class:0,baseline_exact:0};
    for(let i=0;i<r.n;i++){
      const rule=rules[rnd(rules.length)],x=BigInt(rnd(41)-20),y=BigInt(rnd(41)-20);
      const truth=generate(rule,x,y,prefixLength+32),prefix=truth.slice(0,prefixLength),future=truth.slice(prefixLength).join(",");
      const p=predict(prefix,32);r[p.status]++;
      if(p.status==="accepted"&&p.future===future)r.exact++;
      if(generate([2n,-1n,0n],prefix.at(-2),prefix.at(-1),34).slice(2).join(",")===future)r.baseline_exact++;
    }
    if(r.exact!==r.accepted||r.out_of_class!==0)throw Error("in-class regression");
    rows.push(r);
  }
  let rejected=0;
  for(let i=0;i<128;i++){const offset=BigInt(i);const z=Array.from({length:8},(_,k)=>(BigInt(k)+offset)**3n);if(predict(z,32).status==="out_of_class")rejected++;}
  if(rejected!==128||rows[0].ambiguous===0)throw Error("abstention regression");
  return {protocol:"phi-v4-blind-bounded-recurrence",scope:"synthetic symbolic rule enumeration; exact arithmetic; 175 hypotheses; no family labels; no neural or production claim",rows,out_of_class:{n:128,rejected},max_hypotheses:rules.length};
})(),null,2));
