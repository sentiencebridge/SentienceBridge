// Fixed server-owned ticks. Only one queued input per participant per tick.
import {randomBytes} from 'node:crypto';
export function createRoom42(){const players=new Map();let tick=0;const ward=new Set(),fighters=new Set();let guardianHP=60;return {
 join(id){if(typeof id!=='string'||!/^[a-z0-9_-]{1,24}$/.test(id)||players.size>=4||[...players.values()].some(p=>p.id===id))return null;const token=randomBytes(24).toString('hex');players.set(token,{id,x:0,z:0,seq:-1,pending:null,warded:false,strikeAt:0});return token;},
 queue(token,cmd){const p=players.get(token);if(!p||p.pending||!cmd||!['seq,x,z','act,seq,x,z'].includes(Object.keys(cmd).sort().join(','))||(cmd.act!==undefined&&!['ward','strike'].includes(cmd.act))||!Number.isSafeInteger(cmd.seq)||cmd.seq!==p.seq+1||![cmd.x,cmd.z].every(x=>typeof x==='number'&&Number.isFinite(x)&&Math.abs(x)<=1))return false;p.pending={...cmd};return true;},
 advance(){for(const p of players.values()){const c=p.pending;if(!c)continue;const n=Math.max(1,Math.hypot(c.x,c.z));p.x=Math.max(-28,Math.min(28,p.x+.24*c.x/n));p.z=Math.max(-28,Math.min(28,p.z+.24*c.z/n));p.seq=c.seq;p.pending=null;if(c.act==='ward'&&Math.hypot(p.x,p.z)<=1&&!p.warded){p.warded=true;ward.add(p.id);}if(c.act==='strike'&&ward.size>=2&&guardianHP>0&&Math.hypot(p.x-2,p.z)<=2.2&&tick>=p.strikeAt){p.strikeAt=tick+10;fighters.add(p.id);guardianHP=Math.max(fighters.size>=2?0:10,guardianHP-10);}}tick++;},
 leave(token){return players.delete(token);},
 snapshot(token){if(!players.has(token))return null;return {tick,sharedQuest:{contributors:ward.size,complete:ward.size>=2},guardian:{hp:guardianHP,contributors:fighters.size,complete:guardianHP===0&&fighters.size>=2},players:[...players.values()].map(({id,x,z,seq})=>({id,x,z,seq}))};}
};}
