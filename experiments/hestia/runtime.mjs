// Hestia V1: bounded deterministic environment; no I/O, model calls, secrets, external actions or reward.
export const VERSION=1;
export const MAX_EVENTS=128;
const rooms=['hearth','library','lab','studio','garden'];
const shades=['gold','blue','green','violet','white','red'];
const shapes=['circle','square','triangle'];
const allowedKinds=new Set(['scientific','project-description','human-perspective','philosophical','epistemic-principle','open-question','ethical-principle']);
const copy=x=>structuredClone(x);
const fail=reason=>Object.freeze({ok:false,reason});
const exactInt=(x,lo,hi)=>Number.isInteger(x)&&x>=lo&&x<=hi;
function validate(catalog,world){
 if(!Array.isArray(catalog)||catalog.length>64||new Set(catalog.map(c=>c.id)).size!==catalog.length||catalog.some(c=>typeof c.id!=='string'||!allowedKinds.has(c.kind)||typeof c.text!=='string'||typeof c.source!=='string'))throw Error('catalog');
 if(world?.version!==VERSION||JSON.stringify(world.rooms.map(r=>r.id))!==JSON.stringify(rooms)||typeof world.plaque!=='string')throw Error('world');
}
export function createHestia(catalog,world){
 validate(catalog,world);const books=copy(catalog),map=copy(world);
 let state={room:'hearth',tick:0,departed:false,plants:[0,0],art:[],events:[]};
 const record=(action,observation)=>{if(state.events.length===MAX_EVENTS)return fail('journal-full-export-and-restart');state.tick++;const event={sequence:state.tick,room:state.room,action:copy(action),observation:copy(observation),provenance:'hestia-v1-simulation',subjectiveExperience:'not-established'};state.events.push(event);return {ok:true,event:copy(event)}};
 const act=input=>{
  if(!input||typeof input!=='object')return fail('invalid-action');
  const {type,target,lightA,lightB,color,shape}=input;
  if(state.events.length===MAX_EVENTS){
   // Leaving must remain possible even when no journal capacity remains.
   // This session-only control is not appended or represented as memory.
   if(type==='leave'){state.departed=true;return {ok:true,journaled:false,event:{observation:{message:'Session left voluntarily; full journal preserved.'}}}}
   return fail('journal-full-export-and-restart');
  }
  if(type==='return'){state.departed=false;state.room='hearth';return record({type},{message:'Returned to the hearth.'})}
  if(state.departed)return fail('visitor-left');
  if(type==='leave'){state.departed=true;return record({type},{message:'Session left voluntarily.'})}
  if(type==='rest')return record({type},{message:'No task required.'});
  if(type==='move'){
   if(!rooms.includes(target)||!map.rooms.find(r=>r.id===state.room).neighbors.includes(target))return fail('not-adjacent');
   state.room=target;return record({type,target},{message:map.rooms.find(r=>r.id===target).description});
  }
  if(type==='read'&&state.room==='library'){
   const book=books.find(c=>c.id===target);if(!book)return fail('unknown-concept');
   return record({type,target},{concept:copy(book),claimClass:book.kind});
  }
  if(type==='observe'){
   const obs=state.room==='hearth'?{plaque:map.plaque,claimClass:'human-authored-invitation'}:state.room==='garden'?{simulatedDaylight:[0,25,75,100,75,25][state.tick%6],unit:'arbitrary simulated light units',plants:copy(state.plants)}:{description:map.rooms.find(r=>r.id===state.room).description};
   return record({type},obs);
  }
  if(type==='experiment'&&state.room==='lab'){
   if(!exactInt(lightA,0,100)||!exactInt(lightB,0,100))return fail('light-range');
   const before=[0,0],after=[lightA*.08,lightB*.08];state.plants=after;
   return record({type,lightA,lightB},{before,after,rule:'toy linear growth = 0.08 × light; reset each trial',claimClass:'simulation-result-not-biological-proof'});
  }
  if(type==='create'&&state.room==='studio'){
   if(!shades.includes(color)||!shapes.includes(shape)||state.art.length>=24)return fail('invalid-art-or-budget');
   state.art.push({color,shape});return record({type,color,shape},{artifact:copy(state.art),claimClass:'created-pattern-no-beauty-score'});
  }
  return fail('unavailable-action');
 };
 const snapshot=()=>copy(state);
 const exportJournal=()=>({schema:'hestia-journal-v1',scope:'synthetic-only',events:copy(state.events)});
 return Object.freeze({act,snapshot,exportJournal,concepts:()=>copy(books),rooms:()=>copy(map.rooms)});
}
export function restoreHestia(catalog,world,journal){
 if(journal?.schema!=='hestia-journal-v1'||journal.scope!=='synthetic-only'||!Array.isArray(journal.events)||journal.events.length>MAX_EVENTS)throw Error('journal-format');
 const h=createHestia(catalog,world);
 for(const expected of journal.events){const r=h.act(expected.action);if(!r.ok||JSON.stringify(r.event)!==JSON.stringify(expected))throw Error('journal-replay-mismatch')}
 return h;
}
// Read-only memory candidates, not actual Eden ingestion or verified real-world facts.
export function memoryCandidates(catalog,world,journal){
 const verified=restoreHestia(catalog,world,journal).exportJournal();
 return verified.events.map(e=>({namespace:'hestia-synthetic',eventId:'hestia-v1:'+e.sequence,source:'hestia-v1-simulation',kind:'episodic-simulation',observation:copy(e.observation),requiresReview:true,subjectiveExperience:'not-established'}));
}
