// Combine full positive world distributions, not hard conclusions.
export function mixExperts(experts,weights){
 if(!experts.length||experts.length!==weights.length||weights.some(w=>!Number.isFinite(w)||w<=0)||Math.abs(weights.reduce((a,b)=>a+b,0)-1)>1e-9)throw Error('Invalid expert weights');
 const ws=experts.flatMap((worlds,expert)=>{
  if(!worlds.length||worlds.some(w=>!Number.isFinite(w.p)||w.p<=0)||Math.abs(worlds.reduce((a,w)=>a+w.p,0)-1)>1e-9)throw Error('Invalid expert worlds');
  return worlds.map(w=>({...w,expert,p:w.p*weights[expert]}));
 });
 return ws;
}
export function expertMass(worlds,n){
 const mass=Array(n).fill(0);
 for(const w of worlds){if(!Number.isInteger(w.expert)||w.expert<0||w.expert>=n||!Number.isFinite(w.p)||w.p<=0)throw Error('Invalid posterior');mass[w.expert]+=w.p;}
 if(mass.some(p=>!(p>0))||Math.abs(mass.reduce((a,b)=>a+b,0)-1)>1e-9)throw Error('Invalid posterior mass');
 return mass;
}
export function fixedShare(p,share){
 if(!p.length||p.some(x=>!Number.isFinite(x)||x<0)||Math.abs(p.reduce((a,b)=>a+b,0)-1)>1e-9||!Number.isFinite(share)||share<0||share>1)throw Error('Invalid share');
 return p.map(x=>(1-share)*x+share/p.length);
}
