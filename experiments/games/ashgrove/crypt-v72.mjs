// Original three-room crypt with narrow connecting passages. Coordinates are tile centers.
export const ROOMS=Object.freeze([{name:'Lantern Hall',x:-10,z:-9,w:10,h:10},{name:'Echo Gallery',x:0,z:0,w:10,h:10},{name:'Warden Sanctum',x:10,z:9,w:12,h:12}].map(Object.freeze));
const tiles=new Set();
function rect(x,z,w,h){for(let i=x-w/2;i<x+w/2;i++)for(let j=z-h/2;j<z+h/2;j++)tiles.add(i+','+j)}
for(const r of ROOMS)rect(r.x,r.z,r.w,r.h);
rect(-5,-9,4,4);rect(-3,-5,4,10);rect(5,0,4,4);rect(7,5,4,12);
export const FLOOR=Object.freeze([...tiles].map(k=>Object.freeze(k.split(',').map(Number))));
export function walkable(x,z){return Number.isFinite(x)&&Number.isFinite(z)&&tiles.has(Math.round(x)+','+Math.round(z))}
export function lineOfSight(a,b){const n=Math.ceil(Math.hypot(b.x-a.x,b.z-a.z)*4);for(let i=0;i<=n;i++){const f=n?i/n:0;if(!walkable(a.x+(b.x-a.x)*f,a.z+(b.z-a.z)*f))return false}return true}
export function moveCrypt(p,x,z){if(walkable(x,p.z))p.x=x;if(walkable(p.x,z))p.z=z;}
export function walls(){const out=[];for(const [x,z] of FLOOR)for(const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1]])if(!tiles.has((x+dx)+','+(z+dz)))out.push({x:x+dx/2,z:z+dz/2,vertical:dx!==0});return out}
export function chamber(p){return ROOMS.find(r=>Math.abs(p.x-r.x)<r.w/2&&Math.abs(p.z-r.z)<r.h/2)?.name??'Stone passage'}
