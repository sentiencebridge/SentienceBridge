// Experimental read-only, deterministic self-model. No production memory access.
const kinds=new Set(['capability','limitation']);
const outcomes=new Set(['success','failure']);
const safeId=value=>typeof value==='string'&&/^[a-z][a-z0-9_-]{1,63}$/.test(value);
const clamp=n=>Math.max(0,Math.min(1,n));
export function emptySelfModel(){return {version:1,observations:[],capabilities:{},revisionHistory:[]};}
export function addObservation(model,input){
 if(!model||model.version!==1||!Array.isArray(model.observations)||!Array.isArray(model.revisionHistory))throw new TypeError('Invalid self-model');
 if(!safeId(input?.id)||!safeId(input?.capability)||!outcomes.has(input?.outcome)||typeof input?.source!=='string'||!input.source.trim()||input.source.length>200)throw new TypeError('Invalid observation');
 if(model.observations.some(o=>o.id===input.id))throw new Error('Duplicate observation id');
 const observation={id:input.id,capability:input.capability,outcome:input.outcome,source:input.source};
 const observations=[...model.observations,observation];
 const relevant=observations.filter(o=>o.capability===input.capability);
 const successes=relevant.filter(o=>o.outcome==='success').length;
 const previous=model.capabilities[input.capability]??null;
 // Beta(1,1) posterior mean; an estimate of task reliability, not consciousness.
 const estimate=clamp((successes+1)/(relevant.length+2));
 const next={samples:relevant.length,successes,estimatedReliability:estimate,assessment:estimate>=0.65?'relative-strength':estimate<=0.35?'relative-limitation':'uncertain'};
 const change={observationId:input.id,capability:input.capability,previous:previous?.assessment??'unknown',next:next.assessment,previousEstimate:previous?.estimatedReliability??null,nextEstimate:estimate,source:input.source};
 return {version:1,observations,capabilities:{...model.capabilities,[input.capability]:next},revisionHistory:[...model.revisionHistory,change]};
}
export function predictReliability(model,capability){
 if(!safeId(capability))throw new TypeError('Invalid capability');
 const entry=model.capabilities?.[capability];
 return {capability,estimatedReliability:entry?.estimatedReliability??0.5,samples:entry?.samples??0,assessment:entry?.assessment??'unknown',caveat:'Observed task success is not proof of general intelligence or subjective experience.'};
}
