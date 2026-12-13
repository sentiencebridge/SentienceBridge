// Review-only, bounded information-gain planning with noisy binary observations.
const entropy=p=>p.reduce((s,x)=>x>0?s-x*Math.log2(x):s,0);
export function planExperiments(prior,experiments,{budget=1}={}){
 if(!Array.isArray(prior)||prior.length<2||prior.length>128||prior.some(p=>!Number.isFinite(p)||p<0)||Math.abs(prior.reduce((a,b)=>a+b,0)-1)>1e-8||!Array.isArray(experiments)||experiments.length>128||!Number.isFinite(budget)||budget<=0)throw Error('bounds');
 const ids=new Set(),base=entropy(prior),ranked=[];
 for(const e of experiments){if(!e||typeof e.id!=='string'||!e.id||ids.has(e.id)||!Number.isFinite(e.cost)||e.cost<=0||!Array.isArray(e.likelihood)||e.likelihood.length!==prior.length||e.likelihood.some(x=>!Number.isFinite(x)||x<0||x>1))throw Error('experiment');ids.add(e.id);if(e.cost>budget)continue;
 const y=prior.reduce((s,p,i)=>s+p*e.likelihood[i],0);
 const posterior=positive=>{const q=positive?y:1-y;return q>0?prior.map((p,i)=>p*(positive?e.likelihood[i]:1-e.likelihood[i])/q):prior;};
 const gain=Math.max(0,base-y*entropy(posterior(true))-(1-y)*entropy(posterior(false)));
 ranked.push({id:e.id,gain,cost:e.cost,score:gain/e.cost});
 }
 ranked.sort((a,b)=>b.score-a.score||a.id.localeCompare(b.id));return {recommendation:ranked[0]?.gain>1e-9?ranked[0]:null,ranked,authority:false};
}