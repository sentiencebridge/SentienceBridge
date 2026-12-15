// Standalone bounded CPU experiment. Run: node experiments/cognitive-exchange/v9-gate-pilot.cjs
function experiment(){
 const rates=[1,.97,.94,.85],groups=['stable','abrupt','gradual','late'];
 const sigmoid=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
 function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296}}
 function data(seed,n,mode){const r=rng(seed),rows=[];for(let i=0;i<n;i++){let p=.1+.8*r(),q=.1+.8*r(),c=mode==='late'?34+Math.floor(r()*4):10+Math.floor(r()*20),obs=[],prob=p;for(let t=0;t<40;t++){let f=mode==='stable'?0:mode==='gradual'?Math.max(0,Math.min(1,(t-c)/12)):+(t>=c);prob=p*(1-f)+q*f;obs.push(+(r()<prob))}let e=rates.map(rate=>{let a=1,b=2;for(let t=0;t<40;t++){let w=rate**(39-t);a+=obs[t]*w;b+=w}return a/b});let mean=(a,b)=>obs.slice(a,b).reduce((x,y)=>x+y,0)/(b-a);let x=[1,Math.abs(mean(0,20)-mean(20,40)),Math.abs(mean(0,30)-mean(30,40)),Math.abs(mean(0,35)-mean(35,40)),Math.abs(e[0]-e[3])];let y=0;for(let k=0;k<32;k++)y+=+(r()<prob);rows.push({x,e,y:y/32})}return rows}
 const predict=(row,w)=>{let a=sigmoid(row.x.reduce((s,x,j)=>s+x*w[j],0));return row.e[0]+a*(row.e[3]-row.e[0])};
 const score=(rows,f)=>rows.reduce((s,r)=>{let p=f(r);return s+p*p-2*p*r.y+r.y},0)/rows.length;
 let results=[];for(const seed of [71011,71012,71013]){const train=groups.slice(0,3).flatMap((m,i)=>data(seed+100*i,1024,m));let w=[-2,0,0,0,0];for(let epoch=0;epoch<120;epoch++){let grad=w.map(()=>0);for(const row of train){let a=sigmoid(row.x.reduce((s,x,j)=>s+x*w[j],0)),d=row.e[3]-row.e[0],p=row.e[0]+a*d;for(let j=0;j<w.length;j++)grad[j]+=2*(p-row.y)*d*a*(1-a)*row.x[j]}for(let j=0;j<w.length;j++)w[j]-=15*grad[j]/train.length;}
 for(let i=0;i<groups.length;i++){const rows=data(seed+20000+100*i,1024,groups[i]);let brier={learned:score(rows,r=>predict(r,w)),equal:score(rows,r=>r.e.reduce((a,b)=>a+b)/4),...Object.fromEntries(rates.map((rate,j)=>['discount_'+rate,score(rows,r=>r.e[j])]))};results.push({seed,group:groups[i],n:rows.length,brier});}}
 return {protocol:'exchange-v9-gate-pilot',scope:'Independent JavaScript synthetic pilot, 3 fresh seeds, late shift held out, 32 future outcomes per history, no production or model checkpoint writes. Not a matched rerun of V8.',results};
}
console.log(JSON.stringify(experiment(), null, 2));
