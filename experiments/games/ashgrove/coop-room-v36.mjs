// Local authoritative movement-room simulation, not yet a network service.
export function createRoom(){const players=new Map();let tick=0;return {
 join(id){if(typeof id!=='string'||!/^[a-z0-9_-]{1,24}$/.test(id)||players.has(id)||players.size>=4)return false;players.set(id,{x:0,z:0,seq:-1});return true;},
 step(id,cmd){const p=players.get(id);if(!p||!cmd||Object.keys(cmd).sort().join(',')!=='seq,x,z'||!Number.isSafeInteger(cmd.seq)||cmd.seq!==p.seq+1||![cmd.x,cmd.z].every(x=>Number.isFinite(x)&&Math.abs(x)<=1))return false;const n=Math.max(1,Math.hypot(cmd.x,cmd.z));p.x=Math.max(-28,Math.min(28,p.x+.24*cmd.x/n));p.z=Math.max(-28,Math.min(28,p.z+.24*cmd.z/n));p.seq=cmd.seq;tick++;return true;},
 leave(id){return players.delete(id);},snapshot(){return {tick,players:[...players].map(([id,p])=>({id,...p}))};}
};}
