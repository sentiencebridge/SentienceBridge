function exchange23(){
const rates=[1,.97,.94,.85],groups=['stable','abrupt','gradual','late','reversal','oscillating'];function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
const logB=Array.from({length:41},(_,n)=>Array.from({length:n+1},(_,k)=>{let x=0;for(let i=1;i<=k;i++)x+=Math.log(i);for(let i=1;i<=n-k;i++)x+=Math.log(i);for(let i=1;i<=n+1;i++)x-=Math.log(i);return x}));
function data(seed,n,mode){const r=rng(seed),rows=[];for(let i=0;i<n;i++){let p=.1+.8*r(),q=.1+.8*r(),c=mode==='late'?34+Math.floor(r()*4):10+Math.floor(r()*20),obs=[],prob=p;for(let t=0;t<40;t++){let f=mode==='stable'?0:mode==='gradual'?Math.max(0,Math.min(1,(t-c)/12)):mode==='reversal'?+(t>=c&&t<35):mode==='oscillating'?+(Math.floor(t/8)%2===1):+(t>=c);prob=p*(1-f)+q*f;obs.push(+(r()<prob))}let e=rates.map(rate=>{let a=1,b=2;for(let t=0;t<40;t++){let w=rate**(39-t);a+=obs[t]*w;b+=w}return a/b});let y=0;for(let k=0;k<32;k++)y+=+(r()<prob);let sums=[0];for(let x of obs)sums.push(sums.at(-1)+x);rows.push({sums,e,y:y/32})}return rows}
function bayes(row,prior){let s=row.sums,k=s[40],p=[(k+1)/42],w=[Math.log(1-prior)+logB[40][k]];for(let c=4;c<=38;c++){let a=s[c],b=k-a;w.push(Math.log(prior/35)+logB[c][a]+logB[40-c][b]);p.push((b+1)/(42-c))}let mx=Math.max(...w),weights=w.map(x=>Math.exp(x-mx));return p.reduce((t,x,i)=>t+x*weights[i],0)/weights.reduce((a,b)=>a+b)}
const score=(rows,f)=>rows.reduce((s,r)=>{let p=f(r);return s+p*p-2*p*r.y+r.y},0)/rows.length;
function multi(row,prior){const s=row.sums,k=s[40],p=[(k+1)/42],w=[Math.log(1-prior)+logB[40][k]];let pairs=[];for(let c=4;c<=34;c++)for(let d=c+4;d<=38;d++)pairs.push([c,d]);for(let c=4;c<=38;c++){let a=s[c],b=k-a;p.push((b+1)/(42-c));w.push(Math.log(prior*.5/35)+logB[c][a]+logB[40-c][b])}for(let [c,d] of pairs){let a=s[c],b=s[d]-a,f=k-s[d];p.push((f+1)/(42-d));w.push(Math.log(prior*.25/pairs.length)+logB[c][a]+logB[d-c][b]+logB[40-d][f]);p.push((a+f+1)/(c+40-d+2));w.push(Math.log(prior*.25/pairs.length)+logB[c+40-d][a+f]+logB[d-c][b])}let mx=Math.max(...w),weights=w.map(x=>Math.exp(x-mx));return p.reduce((t,x,i)=>t+x*weights[i],0)/weights.reduce((a,b)=>a+b)}
const blend=(r,p,a)=>a*multi(r,p)+(1-a)*r.e[0];
const experts=(r,p)=>[r.e[0],bayes(r,p),multi(r,p),r.e[3]];
const mix=(r,w)=>r.pred.reduce((a,x,i)=>a+x*w[i],0);

// Cross-validate disagreement shrinkage using a separate calibration sample.
// No access to regime names at inference. The last regime is held out throughout.
let rows=[];
for(const seed of [72301,72302,72303]){
 const prior=.7;
 const cached=(g,k,n)=>data(k,n,g).map(r=>({...r,pred:experts(r,prior)}));
 const train=groups.slice(0,5).map((g,i)=>cached(g,seed+100*i,768));
 const calibration=groups.slice(0,5).map((g,i)=>cached(g,seed+100*i+10000,256));
 const grid=[];
 for(let a=0;a<=8;a++)for(let b=0;b<=8-a;b++)for(let c=0;c<=8-a-b;c++)
  grid.push([a,b,c,8-a-b-c].map(v=>v/8));
 const lowest=xs=>xs.reduce((a,b)=>a.loss<=b.loss?a:b);
 const ideal=train.map(g=>Math.min(...[0,1,2,3].map(j=>score(g,r=>r.pred[j]))));
 const pool=grid.map(w=>({w,loss:Math.max(...train.map((g,i)=>score(g,r=>mix(r,w))-ideal[i]))}));
 const min=lowest(pool).loss;
 const near=pool.filter(k=>k.loss<=min+.001);
 const weights=grid[0].map((_,i)=>near.reduce((a,k)=>a+k.w[i],0)/near.length);
 const bucket=r=>Math.min(2,Math.floor(Math.abs(r.e[0]-r.e[3])/.08));
 const gates=[0,1,2].map(i=>{
  const g=train.flat().filter(r=>bucket(r)===i);
  return g.length?lowest(grid.map(w=>({w,loss:score(g,r=>mix(r,w))}))).w:weights;
 });
 const pred=(r,s)=>s*mix(r,gates[bucket(r)])+(1-s)*mix(r,weights);
 const tune=data=>lowest([0,.25,.5,.75,1].map(s=>({s,loss:Math.max(...data.map(g=>score(g,r=>pred(r,s))-score(g,r=>pred(r,0))))}))).s;
 const tuned=tune(calibration);
 for(const [i,group] of groups.entries()){
  const d=cached(group,seed+20000+i*100,1024);
  const loss=s=>score(d,r=>pred(r,s));
  rows.push({seed,group,n:d.length,tuned,average:loss(0),full:loss(1),selected:loss(tuned)});
 }
}
return {protocol:'exchange-v23',rows};
}
console.log(JSON.stringify(exchange23()));
