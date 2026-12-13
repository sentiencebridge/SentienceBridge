import assert from 'node:assert/strict';
export function paired(rows,key,a,b,seed=350057,n=5000){
 const groups=new Map();
 for(const r of rows){if(![a,b].includes(r[key]))continue;const id=r.id;const arm=String(r[key]);if(!groups.has(id))groups.set(id,{});const g=groups.get(id);assert(!(arm in g));assert(Number.isFinite(r.utility));g[arm]=r.utility;}
 const d=[...groups.values()].map(g=>{assert(String(a) in g&&String(b) in g);return g[b]-g[a];});
 assert(d.length>0);const mean=d.reduce((s,v)=>s+v,0)/d.length;
 const sample=[];for(let i=0;i<n;i++){let v=0;for(let j=0;j<d.length;j++){seed=(Math.imul(seed,1664525)+1013904223)>>>0;v+=d[Math.floor(seed/4294967296*d.length)];}sample.push(v/d.length);}
 sample.sort((a,b)=>a-b);
 return {roots:d.length,mean,interval:[sample[Math.floor(n*.025)],sample[Math.floor(n*.975)]],positive:d.filter(v=>v>1e-10).length,negative:d.filter(v=>v< -1e-10).length};
}
