// Learn whether responding to a verified descriptor mismatch pays off.
// Only observable features enter the frozen selector; default is observe-only.
export const SCOPES=['none','local','global'];
export const emptyResponse=()=>({version:1,frozen:false,tables:[{},{},{}],grades:[]});
export function responseFeatures({state,report,remaining,ledger,used,stagnation}){
 const mismatch=ledger.records.find(r=>r.status==='mismatch');
 if(!mismatch)throw Error('No observed mismatch');
 const linked=remaining.filter(d=>d.topic==='target'&&['report','audit'].includes(d.kind)&&[mismatch.declared,mismatch.corrected].includes(d.origin)).length;
 return {phase:report.claim.assessment,left:remaining.length-4,kind:mismatch.kind,used:Math.min(1,used),stagnation:Math.min(2,stagnation),linked:Math.min(2,linked)};
}
const keys=(f,scope)=>[scope, [scope,f.left,f.phase].join('|'),[scope,f.left,f.phase,f.kind,f.used,f.linked,f.stagnation].join('|')];
export function observeResponse(m,g){
 if(m.frozen||m.version!==1||!g.id.startsWith('train_')||!['local','global'].includes(g.scope)||!Number.isFinite(g.delta)||g.grader!=='synthetic:external_fixture_grader')throw Error('Invalid response grade');
 if(m.grades.some(x=>x.id===g.id))throw Error('Duplicate grade');
 for(const [i,k] of keys(g.features,g.scope).entries()){
  const t=m.tables[i][k]||{n:0,sum:0};m.tables[i][k]={n:t.n+1,sum:t.sum+g.delta};
 }
 m.grades.push(structuredClone(g));return m;
}
export const freezeResponse=m=>({...structuredClone(m),frozen:true});
export function chooseResponse(m,f,{pooled=false}={}){
 if(!m.frozen)throw Error('Frozen model required');
 const estimates=['local','global'].map(scope=>{
  let value=0;const samples=[];
  for(const [i,k] of keys(f,scope).entries()){
   if(pooled&&i>0)break;
   const t=m.tables[i][k]||{n:0,sum:0};samples.push(t.n);value=(t.sum+8*value)/(t.n+8);
  }
  return {scope,gain:value,samples,support:pooled?samples[0]:Math.max(samples[1],samples[2])};
 }).sort((a,b)=>b.gain-a.gain);
 const best=estimates.find(x=>x.support>=8&&x.gain>.04);
 return {scope:best?.scope||'none',features:f,estimates,reason:best?'learned-positive-response-value':'preserve-declared-links'};
}
