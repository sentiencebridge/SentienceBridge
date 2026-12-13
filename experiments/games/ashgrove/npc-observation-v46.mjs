// Bounded NPC observation memory prototype. Hand-coded retrieval, not neural or conscious.
const allowed=new Set(['trade','quest','help','visit']);
export function observe(history,event){if(!Array.isArray(history)||history.length>32||!event||!allowed.has(event.kind)||typeof event.actor!=='string'||!event.actor||event.actor.length>64||!Number.isSafeInteger(event.tick)||event.tick<0||history.some(e=>e.tick>event.tick))throw Error('invalid observation');return [...history,{kind:event.kind,actor:event.actor,tick:event.tick}].slice(-32);}
export function recall(history,actor,now){return history.filter(e=>e.actor===actor&&e.tick<=now).sort((a,b)=>b.tick-a.tick).slice(0,3);}
