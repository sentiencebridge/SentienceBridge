// Original three-room crypt with narrow connecting passages. Coordinates are tile centers.
export const ROOMS=Object.freeze([{name:'Lantern Hall',x:-10,z:-9,w:10,h:10},{name:'Echo Gallery',x:0,z:0,w:10,h:10},{name:'Warden Sanctum',x:10,z:9,w:12,h:12}].map(Object.freeze));
const tiles=new Set();
function rect(x,z,w,h){for(let i=x-w/2;i<x+w/2;i++)for(let j=z-h/2;j<z+h/2;j++)tiles.add(i+','+j)}
for(const r of ROOMS)rect(r.x,r.z,r.w,r.h);
rect(-5,-9,4,4);rect(-3,-5,4,10);rect(5,0,4,4);rect(7,5,4,12);
export const FLOOR=Object.freeze([...tiles].map(k=>Object.freeze(k.split(',').map(Number))));
export function walkable(x,z){return Number.isFinite(x)&&Number.isFinite(z)&&tiles.has(Math.round(x)+','+Math.round(z))}
export function lineOfSight(a,b){if(!a||!b||!walkable(a.x,a.z)||!walkable(b.x,b.z))return false;const n=Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)*4);for(let i=0;i<=n;i++){const f=n?i/n:0;if(!walkable(a.x+(b.x-a.x)*f,a.z+(b.z-a.z)*f))return false}return true}
export function moveCrypt(p,x,z){if(lineOfSight(p,{x,z:p.z}))p.x=x;if(lineOfSight(p,{x:p.x,z}))p.z=z;}
export function walls(){const out=[];for(const [x,z] of FLOOR)for(const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1]])if(!tiles.has((x+dx)+','+(z+dz)))out.push({x:x+dx/2,z:z+dz/2,vertical:dx!==0});return out}
export function chamber(p){return ROOMS.find(r=>Math.abs(p.x-r.x)<r.w/2&&Math.abs(p.z-r.z)<r.h/2)?.name??'Stone passage'}

// A single reverse breadth-first field is reused while the player remains in a tile.
// Four-connected movement follows the same floor mask as collision and line of sight.
const dirs=[[1,0],[-1,0],[0,1],[0,-1]];
let fieldKey=null,field=null;
export function flowField(target){
 if(!target||!Number.isFinite(target.x)||!Number.isFinite(target.z))return null;
 const tx=Math.round(target.x),tz=Math.round(target.z),key=tx+','+tz;
 if(!walkable(tx,tz))return null;
 if(key===fieldKey)return field;
 const map=new Map([[key,0]]),queue=[[tx,tz]];
 for(let i=0;i<queue.length;i++){const [x,z]=queue[i],n=map.get(x+','+z);for(const [dx,dz] of dirs){const a=x+dx,b=z+dz,k=a+','+b;if(tiles.has(k)&&!map.has(k)){map.set(k,n+1);queue.push([a,b])}}}
 fieldKey=key;field=Object.freeze({size:map.size,get:k=>map.get(k),has:k=>map.has(k),entries:()=>map.entries(),[Symbol.iterator]:()=>map[Symbol.iterator]()});return field;
}
export function routeDistance(a,b){if(!a||!walkable(a.x,a.z))return Infinity;return flowField(b)?.get(Math.round(a.x)+','+Math.round(a.z))??Infinity}
export function pursueCrypt(e,p,dt,speed,maxDistance=28){
 if(!e||!p||!walkable(e.x,e.z)||!walkable(p.x,p.z)||!Number.isFinite(dt)||dt<=0||!Number.isFinite(speed)||speed<=0||!Number.isFinite(maxDistance)||maxDistance<0){if(e&&typeof e==='object'){e.routeWaypoint=null;e.routeTargetKey=null}return false;}
 const x=Math.round(e.x),z=Math.round(e.z),map=flowField(p),n=map?.get(x+','+z),targetKey=Math.round(p.x)+','+Math.round(p.z);
 if(e.routeTargetKey!==targetKey){e.routeWaypoint=null;e.routeTargetKey=targetKey;}
 if(n===undefined||n===0||n>maxDistance){e.routeWaypoint=null;return false;}
 let waypoint=e.routeWaypoint;
 if(!waypoint||!Number.isInteger(waypoint.x)||!Number.isInteger(waypoint.z)||Math.abs(waypoint.x-x)+Math.abs(waypoint.z-z)>1||!walkable(waypoint.x,waypoint.z)||(map.get(waypoint.x+','+waypoint.z)??Infinity)>n||((waypoint.x!==x||waypoint.z!==z)&&(map.get(waypoint.x+','+waypoint.z)??Infinity)!==n-1)||Math.hypot(waypoint.x-e.x,waypoint.z-e.z)<.05){
  const next=dirs.map(([dx,dz])=>({x:x+dx,z:z+dz})).find(a=>map.get(a.x+','+a.z)===n-1);
  if(!next)return false;waypoint=e.routeWaypoint=next;
 }
 const dx=waypoint.x-e.x,dz=waypoint.z-e.z,l=Math.hypot(dx,dz),step=Math.min(l,speed*dt);
 if(!l)return false;const ox=e.x,oz=e.z;moveCrypt(e,e.x+dx/l*step,e.z+dz/l*step);
 const moved=Math.hypot(e.x-ox,e.z-oz)>1e-6;if(!moved)e.routeWaypoint=null;return moved;
}
