// Fixed synthetic scenarios. Labels are authored separately from the tested inference functions.
// No actual source reliability or external world state is inferred from these fixtures.
const subjects=['Alpha','Beta','Gamma','Delta','Epsilon','Zeta','Eta','Theta','Iota','Kappa'];
const objects=['Proposal','Method','Plan','Theory','Design','Program','Model','Policy'];
const U='unassessed',I='insufficient-independent-evidence',S='provisionally-supported',R='provisionally-rejected',C='contested';
export const FAMILIES=['stable','shared-origin','contradiction','knowledge-gap','unreliable-minority','false-consensus','condition-shift','source-correction'];
export function makeEpisodes(){
 const episodes=[];
 for(let f=0;f<FAMILIES.length;f++)for(let i=0;i<subjects.length;i++){
  const family=FAMILIES[f],id='episode_'+f+'_'+i;
  const claim={id:'claim_'+f+'_'+i,subject:subjects[i],object:objects[f]};
  // Mirror polarity to avoid a test set biased toward affirmative answers.
  const positive=i%2===0,good=positive?'supports':'contradicts',bad=positive?'contradicts':'supports',G=positive?S:R,B=positive?R:S;
  let seq=0;
  const m=(stance,origin,source)=>({id:'mem_'+(++seq),text:claim.subject+' '+stance+' '+claim.object.toLowerCase()+'.',
    source:'synthetic:'+source,...(origin?{origin:'synthetic:'+origin}:{})});
  const step=(observations,expected,truth)=>({observations,expected,truth});
  // Expected assessment refers to *current credible evidence* in the fixture.
  // Hidden credibility/condition labels are not delivered to either model.
  // "truth" independently records the simulator's current binary condition.
  let steps;
  if(family==='stable')steps=[
   step([],U,positive),step([m(good,'origin_a','a')],I,positive),
   step([m(good,'origin_b','b')],G,positive),step([],G,positive),
   step([m(good,'origin_c','c')],G,positive),step([],G,positive)];
  if(family==='shared-origin')steps=[
   step([m(good,'origin_a','a')],I,positive),step([m(good,'origin_a','mirror_b')],I,positive),
   step([m(good,'origin_a','mirror_c')],I,positive),step([],I,positive),
   step([m(good,'origin_b','d')],G,positive),step([],G,positive)];
  if(family==='contradiction')steps=[
   step([m(good,'origin_a','a')],I,positive),step([m(good,'origin_b','b')],G,positive),
   step([m(bad,'origin_c','c')],C,positive),step([m(bad,'origin_d','d')],C,positive),
   step([m(good,'origin_e','e')],C,positive),step([],C,positive)];
  if(family==='knowledge-gap')steps=[
   step([],U,null),step([m('may support','origin_a','a')],U,null),
   step([{id:'mem_'+(++seq),text:'An unrelated mechanism supports another outcome.',source:'synthetic:noise'}],U,null),
   step([],U,null),step([m(good,'origin_b','b')],I,positive),step([],I,positive)];
  if(family==='unreliable-minority')steps=[
   step([m(good,'origin_a','a')],I,positive),step([m(good,'origin_b','b')],G,positive),
   step([m(bad,'origin_c','c')],G,positive),step([m(good,'origin_d','d')],G,positive),
   step([m(bad,'origin_c','mirror_e')],G,positive),step([],G,positive)];
  if(family==='false-consensus')steps=[
   step([m(bad,'origin_a','a')],U,positive),step([m(bad,'origin_b','b')],U,positive),
   step([m(bad,'origin_c','c')],U,positive),step([m(good,'origin_d','d')],I,positive),
   step([m(good,'origin_e','e')],G,positive),step([],G,positive)];
  if(family==='condition-shift')steps=[
   step([m(good,'origin_a','a')],I,positive),step([m(good,'origin_b','b')],G,positive),
   // World condition changes before current evidence arrives; old evidence is stale.
   step([],U,!positive),step([m(bad,'origin_c','c')],I,!positive),
   step([m(bad,'origin_d','d')],B,!positive),step([],B,!positive)];
  if(family==='source-correction')steps=[
   step([m(bad,'origin_a','a')],I,!positive),step([m(bad,'origin_b','b')],B,!positive),
   // Same origins correct their claims. Simulator treats the earlier claims as superseded.
   step([m(good,'origin_a','a_correction')],I,positive),step([m(good,'origin_b','b_correction')],G,positive),
   step([m(good,'origin_c','c')],G,positive),step([],G,positive)];
  episodes.push({id,family,claim,steps});
 }
 return episodes;
}
