// Additional stress suite: a validity check need not invalidate a claim.
// Replace an unrelated lead with an explicit no-change validity result.
// Targets and original evidence packets remain unchanged.
import {makeAcquisitionEpisodes} from './active-curiosity-fixtures.mjs';
export function makeHybridStressEpisodes(){
 return makeAcquisitionEpisodes().filter(ep=>ep.initial.length&&ep.family!=='expired-evidence').map(ep=>{
  const next=structuredClone(ep);
  const i=next.options.findIndex(o=>o.descriptor.topic==='other');
  const id=next.options[i].descriptor.id, memoryId=next.initial[0].id;
  next.options[i]={descriptor:{id,kind:'validity',memoryId,topic:'target'},payload:{observations:[],events:[{id:'evt_stress_validity',kind:'expiry',reviewer:'synthetic:fixture_reviewer',memoryId,validUntil:100}]}};
  next.id='stress_'+ep.id;
  return next;
 });
}
