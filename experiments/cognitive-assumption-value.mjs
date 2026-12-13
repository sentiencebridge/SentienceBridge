// Value of information over finite assumption environments. Uniform
// weights over named possibilities are a heuristic, not a calibrated posterior.
export function resolutionFeatures(table,resolved={}){
 if(!table.complete)return [];
 const worlds=table.worlds.filter(w=>Object.entries(resolved).every(([id,o])=>w.assumptions[id]===o));
 if(!worlds.length)return [];
 const entropy=ws=>{
  const counts=new Map();for(const w of ws)counts.set(w.assessment,(counts.get(w.assessment)||0)+1);
  return [...counts.values()].reduce((s,n)=>{const p=n/ws.length;return s-p*Math.log2(p)},0);
 };
 const before=entropy(worlds);
 return table.ids.filter(id=>!Object.hasOwn(resolved,id)).map(id=>{
  const groups=new Map();
  for(const w of worlds){const o=w.assumptions[id];if(!groups.has(o))groups.set(o,[]);groups.get(o).push(w);}
  const outcomes=[...groups].map(([origin,ws])=>({origin,worlds:ws.length,entropy:entropy(ws),invariant:new Set(ws.map(w=>w.assessment)).size===1}));
  const expectedEntropy=outcomes.reduce((s,o)=>s+o.worlds/worlds.length*o.entropy,0);
  return {id,before,expectedEntropy,informationGain:Math.max(0,before-expectedEntropy),
   invariantFraction:outcomes.reduce((s,o)=>s+o.worlds/worlds.length*Number(o.invariant),0),outcomes};
 });
}
export function chooseResolution(table,resolved={},mode='invariance'){
 const features=resolutionFeatures(table,resolved);
 if(!features.length||features[0].before<1e-12)return {id:null,features,reason:'invariant-or-unavailable'};
 if(!['invariance','entropy'].includes(mode))throw Error('Unknown resolution strategy');
 const ranked=[...features].sort((a,b)=>mode==='entropy'?b.informationGain-a.informationGain||b.invariantFraction-a.invariantFraction:b.invariantFraction-a.invariantFraction||b.informationGain-a.informationGain);
 return {id:ranked[0].id,features,reason:mode};
}
