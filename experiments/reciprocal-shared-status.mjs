// Expand a shared uncertain service status across the same source worlds.
// The status is a planning variable, never a new logical evidence constraint.
export function sharedStatusWorlds(worlds,q){
 if(!Number.isFinite(q)||q<=0||q>=1||!worlds.length||worlds.some(w=>!(w.p>0&&Number.isFinite(w.p))))throw Error('Invalid status prior');
 if(Math.abs(worlds.reduce((s,w)=>s+w.p,0)-1)>1e-9)throw Error('Invalid world mass');
 return worlds.flatMap(w=>[{...w,status:0,p:w.p*(1-q)},{...w,status:1,p:w.p*q}]);
}
export function openProbability(worlds){
 return worlds.reduce((s,w)=>s+(w.status===1?w.p:0),0);
}
