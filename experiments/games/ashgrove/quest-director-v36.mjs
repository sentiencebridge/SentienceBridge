// Deterministic world-state quest proposals; future neural planners use the same validation contract.
export function propose(s){if(!s||s.ended||s.arena||!s.player)return null;const p=s.player;
 if(p.hp<40&&p.herbs===0)return {kind:'recover',target:1,reward:0};
 if(s.npc.quest!=='complete'&&p.kills<3&&s.enemies.some(e=>e.hp>0))return {kind:'defend',target:Math.min(3-p.kills,s.enemies.filter(e=>e.hp>0).length),reward:5};
 if(p.wood<2&&s.trees.some(t=>t.kind==='wood'&&t.stock>0))return {kind:'gather_wood',target:Math.min(2-p.wood,s.trees.filter(t=>t.kind==='wood').reduce((n,t)=>n+t.stock,0)),reward:5};
 if(p.ore<2&&s.trees.some(t=>t.kind==='ore'&&t.stock>0))return {kind:'gather_ore',target:Math.min(2-p.ore,s.trees.filter(t=>t.kind==='ore').reduce((n,t)=>n+t.stock,0)),reward:5};
 return null;}
export function validate(s,q){const p=propose(s);return !!p&&!!q&&typeof q==='object'&&Object.keys(q).sort().join(',')==='kind,reward,target'&&p.kind===q.kind&&p.target===q.target&&p.reward===q.reward;}
export function describe(q){return q.kind==='recover'?'Recover before taking another assignment.':q.kind==='defend'?'Protect the grove: defeat '+q.target+' undead.':q.kind==='gather_wood'?'Collect '+q.target+' wood for the village.':'Collect '+q.target+' ore for the village.';}
