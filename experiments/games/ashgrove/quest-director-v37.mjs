// Bounded world-state director. No model can issue arbitrary code, items or rewards.
const KINDS=['defend','gather_wood','gather_ore'];
export function candidates(s){if(!s?.player||s.ended||s.arena||!s.director||s.director.active)return [];const p=s.player,out=[];
 if(p.hp<40&&!p.herbs&&!p.cookedFish)return [];
 const add=(kind,target)=>{if(target>0&&!s.director.completed.includes(kind))out.push({kind,target,reward:5});};
 if(s.npc.quest!=='complete'&&p.kills<3)add('defend',Math.min(3-p.kills,s.enemies.filter(e=>e.hp>0).length));
 if(p.wood<2)add('gather_wood',Math.min(2-p.wood,s.trees.filter(t=>t.kind==='wood').reduce((n,t)=>n+t.stock,0)));
 if(p.ore<2)add('gather_ore',Math.min(2-p.ore,s.trees.filter(t=>t.kind==='ore').reduce((n,t)=>n+t.stock,0)));
 return out;
}
export function propose(s){return candidates(s)[0]??null;}
function same(a,b){return a&&b&&typeof b==='object'&&Object.keys(b).sort().join(',')==='kind,reward,target'&&a.kind===b.kind&&a.target===b.target&&a.reward===b.reward;}
export function validate(s,q){return candidates(s).some(a=>same(a,q));}
function count(s,kind){return kind==='defend'?s.player.kills:kind==='gather_wood'?s.player.gatheredWood:s.player.gatheredOre;}
export function accept(s,q){if(!validate(s,q))return false;s.director.active={...q,start:count(s,q.kind)};return true;}
export function status(s){const q=s?.director?.active;if(!q)return null;return {kind:q.kind,target:q.target,progress:Math.min(q.target,Math.max(0,count(s,q.kind)-q.start)),reward:q.reward};}
export function claim(s){if(!s||s.ended||s.arena)return false;const q=status(s);if(!q||!KINDS.includes(q.kind)||q.progress!==q.target||s.director.completed.includes(q.kind)||Math.hypot(s.player.x-s.npc.x,s.player.z-s.npc.z)>=3)return false;s.director.completed.push(q.kind);s.director.active=null;s.player.gold+=5;s.npc.memory.push('director:'+q.kind);return true;}
export function describe(q){return q.kind==='defend'?'Protect the grove: defeat '+q.target+' undead.':q.kind==='gather_wood'?'Collect '+q.target+' wood for the village.':'Collect '+q.target+' ore for the village.';}
