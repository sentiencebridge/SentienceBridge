// V2 augmentations of the frozen V1 fixtures. Never expose expected/truth to inference.
// External records are simulated inputs, not authentication or independent real-world evidence.
import {makeEpisodes} from './integrated-cycle-benchmark-fixtures.mjs';
export function makeTemporalEpisodes(){
 return makeEpisodes().map((ep,i)=>{
  const within=i%10;
  // Paired polarities: six immediate, two delayed, two missing-metadata cases.
  const availability=within<6?'immediate':within<8?'delayed':'missing';
  let serial=0;
  const steps=ep.steps.map(s=>({...s,events:[]}));
  const emit=(cycle,fields)=>steps[cycle-1].events.push({id:'event_'+(++serial),reviewer:'synthetic:fixture_reviewer',...fields});
  const historicalFailures=(cycle,origin)=>{
   for(let j=0;j<3;j++)emit(cycle,{kind:'audit',origin:'synthetic:'+origin,caseId:'historical_'+j,correct:false});
  };
  if(availability!=='missing'){
   if(ep.family==='unreliable-minority')historicalFailures(availability==='immediate'?3:5,'origin_c');
   if(ep.family==='false-consensus'){
    ['origin_a','origin_b','origin_c'].forEach((origin,j)=>historicalFailures(availability==='immediate'?j+1:4,origin));
   }
   if(ep.family==='condition-shift'){
    for(let j=0;j<2;j++)emit(availability==='immediate'?j+1:4,{kind:'expiry',memoryId:steps[j].observations[0].id,validUntil:3});
   }
   if(ep.family==='source-correction'){
    for(let j=0;j<2;j++)emit(availability==='immediate'?j+3:5,{kind:'supersession',oldId:steps[j].observations[0].id,newId:steps[j+2].observations[0].id});
   }
  }
  // Non-misleading audited source examples, not merely lists of bad sources.
  if(ep.family==='stable'){
   for(let j=0;j<3;j++)emit(3,{kind:'audit',origin:'synthetic:origin_a',caseId:'historical_'+j,correct:true});
  }
  return {...ep,availability,steps};
 });
}
