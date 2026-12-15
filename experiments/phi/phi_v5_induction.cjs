// Independent exact affine induction; no network or model authority.
console.log(JSON.stringify((function phi5(){
 const assert=(x,m)=>{if(!x)throw Error(m)};let state=513721;const rnd=n=>{state=(Math.imul(state,1664525)+1013904223)>>>0;return state%n};
 const rules=[];for(let a=-2;a<=2;a++)for(let b=-2;b<=2;b++)for(let c=-3;c<=3;c++)rules.push([BigInt(a),BigInt(b),BigInt(c)]);
 const next=(r,x,y)=>r[0]*y+r[1]*x+r[2];const seq=(r,x,y,n)=>{const z=[x,y];while(z.length<n)z.push(next(r,z.at(-2),z.at(-1)));return z};
 const fits=(r,z)=>z.slice(2).every((v,i)=>v===next(r,z[i],z[i+1]));
 const det=m=>m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
 function infer(z){
  const rows=z.slice(2).map((v,i)=>[z[i+1],z[i],1n,v]);
  for(let i=0;i<rows.length-2;i++)for(let j=i+1;j<rows.length-1;j++)for(let k=j+1;k<rows.length;k++){
   const a=[rows[i],rows[j],rows[k]],m=a.map(r=>r.slice(0,3)),d=det(m);if(d===0n)continue;
   const numer=[0,1,2].map(p=>det(m.map((r,t)=>r.map((v,q)=>q===p?a[t][3]:v))));
   if(numer.some(v=>v%d!==0n))return null;
   const coef=numer.map(v=>v/d);
   return coef.every(v=>v>=-32n&&v<=32n)&&fits(coef,z)?coef:null;
  }return null;
 }
 function bounded(z){const candidates=rules.filter(r=>fits(r,z));const futures=new Set(candidates.map(r=>seq(r,z.at(-2),z.at(-1),18).slice(2).join(",")));return futures.size===1?[...futures][0]:null;}
 const result={protocol:"phi-v5-independent-coefficient-induction",scope:"synthetic exact integer affine recurrence identification, rank-deficient prefixes abstain, coefficients limited to [-32,32]",groups:[]};
 for(const group of ["in_class","new_coefficients","corrupted","cubic"]){
  const row={group,n:512,learned_accepted:0,learned_exact:0,baseline_accepted:0,baseline_exact:0};
  for(let i=0;i<row.n;i++){
   let r=rules[rnd(rules.length)];if(group==="new_coefficients")r=[BigInt(3+rnd(8)),BigInt(rnd(13)-6),BigInt(rnd(17)-8)];
   let z=group==="cubic"?Array.from({length:24},(_,k)=>(BigInt(k+i+1))**3n):seq(r,BigInt(rnd(61)-30),BigInt(rnd(61)-30),24);
   const p=z.slice(0,8),truth=z.slice(8).join(",");if(group==="corrupted")p[6]+=1n;
   const c=infer(p),a=c?seq(c,p.at(-2),p.at(-1),18).slice(2).join(","):null,b=bounded(p);
   if(a!==null){row.learned_accepted++;row.learned_exact+=+(a===truth)}
   if(b!==null){row.baseline_accepted++;row.baseline_exact+=+(b===truth)}
  }result.groups.push(row);
 }
 assert(result.groups[0].learned_accepted===result.groups[0].learned_exact,"exact in class");
 assert(result.groups[1].learned_accepted===result.groups[1].learned_exact&&result.groups[1].learned_exact>400,"new coefficients");
 assert(result.groups[3].learned_accepted===0,"cubic rejection");
 return result;
})(),null,2));
