// Signal Garden: original deterministic, local-only puzzle game.
export const SIZE=9;
const cell=(x,y)=>y*SIZE+x;
const adjacent=i=>[[i%SIZE-1,Math.floor(i/SIZE)],[i%SIZE+1,Math.floor(i/SIZE)],[i%SIZE,Math.floor(i/SIZE)-1],[i%SIZE,Math.floor(i/SIZE)+1]].filter(([x,y])=>x>=0&&x<SIZE&&y>=0&&y<SIZE).map(([x,y])=>cell(x,y));
export function reachable(walls,start=0){const blocked=new Set(walls),seen=new Set([start]),q=[start];for(let i=0;i<q.length;i++)for(const n of adjacent(q[i]))if(!blocked.has(n)&&!seen.has(n)){seen.add(n);q.push(n);}return seen;}
export function newGame(seed){if(!Number.isInteger(seed)||seed<0||seed>4294967295)throw Error('Invalid seed');let s=seed>>>0;const rnd=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296};const order=Array.from({length:79},(_,i)=>i+1);for(let i=order.length-1;i>0;i--){let j=Math.floor(rnd()*(i+1));[order[i],order[j]]=[order[j],order[i]];}
 const goals=order.slice(0,3),walls=[];for(const n of order.slice(3)){if(walls.length===18)break;const proposed=[...walls,n],r=reachable(proposed);if([...goals,80].every(i=>r.has(i)))walls.push(n);}
 return {seed,pos:0,goals,walls,collected:[],moves:0,won:false};}
export function move(g,d){if(g.won)return g;const delta={up:[0,-1],down:[0,1],left:[-1,0],right:[1,0]}[d];if(!Array.isArray(delta))return g;const x=g.pos%SIZE+delta[0],y=Math.floor(g.pos/SIZE)+delta[1];if(x<0||y<0||x>=SIZE||y>=SIZE)return g;const pos=cell(x,y);if(g.walls.includes(pos))return g;const collected=g.goals.includes(pos)&&!g.collected.includes(pos)?[...g.collected,pos]:g.collected;return {...g,pos,collected,moves:g.moves+1,won:pos===80&&collected.length===3};}
export function path(g,target){let q=[g.pos],parents=new Map([[g.pos,null]]),w=new Set(g.walls);for(let i=0;i<q.length;i++){let v=q[i];if(v===target){let out=[];for(let n=v;parents.get(n)!==null;n=parents.get(n))out.unshift(n);return out;}for(const n of adjacent(v))if(!w.has(n)&&!parents.has(n)){parents.set(n,v);q.push(n);}}return null;}
