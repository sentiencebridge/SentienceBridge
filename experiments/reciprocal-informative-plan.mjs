// Bounded planning for informative failures. The likelihood model is a
// planning hypothesis, not evidence that can remove an admissible world.
const EPS=1e-12;
function validate(worlds,menu,left){
 if(!worlds.length||!Number.isInteger(left)||left<0||left>2)throw Error('Invalid horizon');
 if(worlds.some(w=>!Number.isFinite(w.p)||w.p<=0||typeof w.assessment!=='string'))throw Error('Invalid world');
 if(new Set(menu.map(a=>a.id)).size!==menu.length||menu.some(a=>!Number.isFinite(a.cost)||a.cost<0||worlds.some(w=>!Object.hasOwn(w.assumptions,a.id))))throw Error('Invalid menu');
}
export function observe(worlds,id,outcome,likelihood){
 // Every failure retains all possible worlds. Strictly positive likelihoods
 // prevent a speculative response model from making a logical conclusion.
 const weighted=[];
 for(const w of worlds){
  const p=likelihood(id,w);
  if(!Number.isFinite(p)||p<=0||p>=1)throw Error('Likelihood must be strictly between zero and one');
  if(outcome.kind==='success'&&w.assumptions[id]!==outcome.origin)continue;
  if(!['success','failure'].includes(outcome.kind))throw Error('Invalid outcome');
  weighted.push({...w,p:w.p*(outcome.kind==='success'?p:1-p)});
 }
 const mass=weighted.reduce((s,w)=>s+w.p,0);
 if(!(mass>0&&Number.isFinite(mass)))throw Error('Outcome outside modeled worlds');
 return {mass,worlds:weighted.map(w=>({...w,p:w.p/mass}))};
}
export function informativePlan(worlds,menu,left,likelihood){
 validate(worlds,menu,left);
 const mass=worlds.reduce((s,w)=>s+w.p,0);
 if(new Set(worlds.map(w=>w.assessment)).size===1)return {id:null,value:1,actions:[]};
 if(!left||!menu.length)return {id:null,value:0,actions:[]};
 const actions=menu.map(a=>{
  const rest=menu.filter(b=>b.id!==a.id);
  const outcomes=[{kind:'failure'},...[...new Set(worlds.map(w=>w.assumptions[a.id]))].map(origin=>({kind:'success',origin}))];
  const branches=outcomes.map(outcome=>{
   const post=observe(worlds,a.id,outcome,likelihood);
   return {outcome,probability:post.mass/mass,plan:informativePlan(post.worlds,rest,left-1,likelihood)};
  });
  if(Math.abs(branches.reduce((s,b)=>s+b.probability,0)-1)>1e-9)throw Error('Branch mass mismatch');
  return {id:a.id,value:branches.reduce((s,b)=>s+b.probability*b.plan.value,0)-a.cost,branches};
 }).sort((a,b)=>b.value-a.value||a.id.localeCompare(b.id));
 return {id:actions[0].value>EPS?actions[0].id:null,value:Math.max(0,actions[0].value),actions};
}
