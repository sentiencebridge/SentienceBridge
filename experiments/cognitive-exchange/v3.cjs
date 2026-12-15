// Bounded synthetic CPU research only.
console.log(JSON.stringify((function exchange3(){
 const assert=(p,m)=>{if(!p)throw Error(m)};
 function rng(seed){let s=seed>>>0;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}}
 const modes=["round_robin","stationary_uncertainty","discounted_uncertainty","adaptive_discount"],groups=["stable","abrupt","gradual"],results=[];
 for(const group of groups){
  const n=256,budget=40,loss=Object.fromEntries(modes.map(m=>[m,0]));
  for(let seed=1;seed<=n;seed++){
   const rand=rng(0x4c7fa1+seed*7919+groups.indexOf(group)*11939),p0=Array.from({length:8},()=>.1+.8*rand()),p1=p0.map(p=>group==="stable"?p:1-p);
   const prob=(j,t)=>{const z=group==="stable"?0:group==="abrupt"?+(t>=20):Math.min(1,t/32);return (1-z)*p0[j]+z*p1[j]};
   const stream=Array.from({length:budget},(_,t)=>p0.map((_,j)=>+(rand()<prob(j,t))));
   const held=p1.map(p=>Array.from({length:32},()=>+(rand()<p)));
   for(const mode of modes){
    const hist=p0.map(()=>[]);let updates=0;
    function posterior(h,t,discount){let a=1,b=1;for(const [k,y] of h){const w=discount**(t-k);a+=w*y;b+=w*(1-y)}return [a,b]}
    function rate(h){if(mode==="discounted_uncertainty")return .94;if(mode!=="adaptive_discount"||h.length<6)return 1;let x=h.slice(-3).reduce((s,v)=>s+v[1],0)/3,y=h.slice(-6,-3).reduce((s,v)=>s+v[1],0)/3;return Math.abs(x-y)>=2/3?.90:.99}
    for(let t=0;t<budget;t++){
     const score=h=>{const [a,b]=posterior(h,t,rate(h));return a*b/((a+b)**2*(a+b+1)**2)};
     const j=mode==="round_robin"?t%8:hist.reduce((k,h,i)=>score(h)>score(hist[k])?i:k,0);
     hist[j].push([t,stream[t][j]]);updates++;
    }
    assert(updates===budget,"budget");
    for(let j=0;j<8;j++){const [a,b]=posterior(hist[j],budget,rate(hist[j])),p=a/(a+b);loss[mode]+=held[j].reduce((s,y)=>s+(p-y)**2,0)/(n*8*32)}
   }
  }results.push({group,episodes:n,query_budget:budget,brier:loss});
 }
 const replay=[];
 for(const mode of ["none","fixed_half","adaptive"]){
  let old=0,newer=0,oldUpdates=0;
  for(let seed=1;seed<=96;seed++){
   const r=rng(seed*773+89317),theta=Array.from({length:4},()=>2*r()-1),shift=.25+1.25*r(),w=[0,0,0,0];
   const examples=(task,n)=>Array.from({length:n},()=>{const x=Array.from({length:4},(_,i)=>i===3?(task?2*r()-1:0):2*r()-1);return [x,x.reduce((s,v,i)=>s+v*(theta[i]+(task&&i===0?shift:0)),0)]});
   const [a,b,va,vb,ta,tb]=[examples(0,64),examples(1,64),examples(0,32),examples(1,32),examples(0,64),examples(1,64)];
   const mse=xs=>xs.reduce((s,[x,y])=>s+(x.reduce((z,v,i)=>z+v*w[i],0)-y)**2,0)/xs.length;
   const step=([x,y])=>{const e=x.reduce((s,v,i)=>s+v*w[i],0)-y;x.forEach((v,i)=>w[i]-=.08*e*v)};
   for(let t=0;t<128;t++)step(a[t%64]);
   for(let t=0;t<128;t++){
    const useOld=mode==="fixed_half"?t%2===0:mode==="adaptive"?mse(va)>mse(vb)&&t%4!==3:false;
    if(useOld)oldUpdates++;step((useOld?a:b)[(t*13)%64]);
   }
   old+=mse(ta)/96;newer+=mse(tb)/96;
  }replay.push({mode,old_mse:old,new_mse:newer,mean_old_updates:oldUpdates/96,updates:128,seeds:96});
 }
 // Distinct root evidence, not merely distinct citations. Local fixture, no authorization.
 const parents=new Map([["a",[]],["b",[]],["x",["a"]],["y",["a"]],["z",["b"]]]);
 function roots(id){assert(parents.has(id),"missing evidence");return parents.get(id).length?new Set(parents.get(id).flatMap(p=>[...roots(p)])):new Set([id])}
 const independent=(a,b)=>![...roots(a)].some(x=>roots(b).has(x));
 assert(!independent("x","y")&&independent("x","z"),"source overlap");
 return {protocol:"cognitive-exchange-v3",scope:"fresh synthetic nonstationary active sampling and validation-only adaptive replay; no integrated models or authorization",curiosity:results,replay,evidence:{shared_root_rejected:true,disjoint_roots_accepted:true,authority:false,human_review:true}};
})(),null,2));
