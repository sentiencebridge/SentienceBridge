// Learn the expected terminal benefit of spending one request on provenance.
// Training labels are paired suffix rewards; evaluation reads a frozen model.
const bucket=n=>n===0?'0':n===1?'1':'2+';
export function checkFeatures(f,descriptor,state,report){
 const m=state.memory.find(x=>x.id===descriptor.reportId);
 const origin=m?.origin||m?.source;
 const audits=report.claim.sourceEstimates.find(x=>x.origin===origin);
 return {...f,age:state.history[0]?.observationIds.includes(m?.id)?'initial':'acquired',
  auditCount:bucket(audits?.samples||0),sameOriginCount:bucket(state.memory.filter(x=>x.id!==m?.id&&(x.origin||x.source)===origin).length)};
}
const keys=f=>['all', [f.left,f.assessment].join('|'),[f.left,f.assessment,f.shared,f.excluded].join('|'),
 [f.left,f.assessment,f.shared,f.excluded,f.active,f.age,f.auditCount,f.sameOriginCount].join('|')];
export const emptyCheckModel=()=>({version:1,frozen:false,tables:[{},{},{},{}],grades:[]});
export function observeCheck(m,g){
 if(m.frozen||m.version!==1||typeof g.id!=='string'||!g.id.startsWith('train_')||!g.features?.acquired||g.features.checked||!Number.isFinite(g.delta)||g.grader!=='synthetic:external_fixture_grader')throw Error('Invalid verification grade');
 for(const [i,k] of keys(g.features).entries()){
  const t=m.tables[i][k]||{n:0,sum:0};m.tables[i][k]={n:t.n+1,sum:t.sum+g.delta};
 }
 m.grades.push(structuredClone(g));
}
export const freezeCheck=m=>({...structuredClone(m),frozen:true});
export function chooseCheck(m,candidates,{pooled=false}={}){
 if(!m.frozen)throw Error('Frozen model required');
 const estimates=candidates.filter(x=>x.features.acquired&&!x.features.checked).map(x=>{
  let value=0;const samples=[];
  for(const [i,k] of keys(x.features).entries()){
   if(pooled&&i>0)break;
   const t=m.tables[i][k]||{n:0,sum:0};samples.push(t.n);value=(t.sum+8*value)/(t.n+8);
  }
  return {id:x.id,gain:value,samples,support:pooled?samples[0]:Math.max(samples[1],samples[2],samples[3])};
 }).sort((a,b)=>b.gain-a.gain);
 const best=estimates.find(x=>x.support>=8&&x.gain>.04);
 return {id:best?.id??null,estimates,reason:best?'positive-verification-value':'continue-evidence-research'};
}
