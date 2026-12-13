import assert from 'node:assert/strict';
import {revise,posterior,rankInvestigations,Learner} from './metacognitive-learning-v71.mjs';
// Identical synthetic cases for each policy; only the selected arm's feedback is disclosed to learner.
const arms=['cheap','deep'],cost={cheap:.015,deep:.055},policies=['adaptive','long_memory','information_gain','fixed_cheap','fixed_deep','no_investigation','oracle'];
const N=3200,half=N/2;
function rng(seed){return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};}
function cases(seed){
 const r=rng(seed),out=[];
 for(let i=0;i<N;i++){
  const truth=r()<.5,reportA=r()<.7?truth:!truth,reportB=r()<.7?truth:!truth,context=reportA===reportB?'agree':'conflict',phase=Number(i>=half);
  const cheapGood=(context==='agree')!==Boolean(phase),accuracy={cheap:cheapGood?.95:.53,deep:cheapGood?.53:.95};
  const reports=Object.fromEntries(arms.map(a=>[a,r()<accuracy[a]?truth:!truth]));
  const initial=revise(.5,[{id:'a',group:'a',report:reportA,accuracy:.7},{id:'b',group:'b',report:reportB,accuracy:.7},{id:'copy',group:'a',report:reportA,accuracy:.7}]);
  out.push({i,truth,context,phase,accuracy,reports,p:initial.p});
 }return out;
}
function run(rows,policy,seed){
 const r=rng(seed+999),m=new Learner({window:policy==='long_memory'?1024:40,explore:.18}),out=[];
 for(const e of rows){
  let a=null;
  if(policy==='adaptive'||policy==='long_memory')a=m.choose(e.context,r());
  else if(policy==='fixed_cheap')a='cheap';
  else if(policy==='fixed_deep')a='deep';
  else if(policy==='oracle'||policy==='information_gain'){
   const menu=arms.map(a=>({id:a,group:a,accuracy:policy==='oracle'?e.accuracy[a]:m.estimate(e.context,a).accuracy,cost:cost[a]}));
   // Force a small randomized exploration budget; no unseen arm feedback.
   const ranked=rankInvestigations(e.p,menu);const u=r();a=policy==='oracle'?ranked[0].id:u<.18?(u<.09?'cheap':'deep'):ranked[0].id;
   // Use learner to record exactly the chosen arm, rather than let its utility policy select.
   if(policy==='information_gain'){assert.equal(m.pending,null);m.pending={c:e.context,arm:a};}
  }
  const estimate=a?(policy==='oracle'?e.accuracy[a]:m.estimate(e.context,a).accuracy):null;
  const p=a?posterior(e.p,e.reports[a],estimate):e.p;
  const brier=(p-Number(e.truth))**2,base=(e.p-Number(e.truth))**2,reward=base-brier-(a?cost[a]:0);
  if(a&&policy!=='oracle'){
   if(policy.startsWith('fixed_'))m.pending={c:e.context,arm:a};
   m.record(e.context,a,e.reports[a]===e.truth,reward);
  }
  const best=arms.reduce((a,b)=>e.accuracy[a]>e.accuracy[b]?a:b);
  out.push({i:e.i,phase:e.phase,utility:reward,brier,correct:Number((p>=.5)===e.truth),best:Number(a===best),a});
 }return out;
}
const avg=(x,k)=>x.reduce((s,r)=>s+r[k],0)/x.length;
const summarize=x=>({n:x.length,utility:avg(x,'utility'),brier:avg(x,'brier'),accuracy:avg(x,'correct'),bestStrategy:avg(x,'best')});
const seeds=[71001,71002,71003,71004,71005,71006],results={};
for(const p of policies){const all=seeds.flatMap(seed=>run(cases(seed),p,seed));results[p]={all:summarize(all),beforeShift:summarize(all.filter(x=>x.i>=half-500&&x.i<half)),earlyAfterShift:summarize(all.filter(x=>x.i>=half&&x.i<half+300)),lateAfterShift:summarize(all.filter(x=>x.i>=N-500))};}
console.log(JSON.stringify({protocol:'cognitive-metacognition-v71',seeds,roundsPerSeed:N,results,authority:false,external_calls:0,caveat:'Synthetic binary cases, supplied group identity, resolved truth after every selected investigation; cost is in Brier-loss units for utility and bit-equivalent proxy for information-gain ranking. Oracle has true simulated source accuracies.'}));
