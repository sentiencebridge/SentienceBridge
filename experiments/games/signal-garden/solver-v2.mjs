import {move} from './engine.mjs';
// Exact shortest path in position + collected-seed state space (at most 648 nodes).
export function solve(g){
 const dirs=['up','left','down','right'],key=s=>s.pos+':'+s.goals.reduce((m,x,i)=>m|(s.collected.includes(x)?1<<i:0),0);
 const q=[{state:g,route:[]}],seen=new Set([key(g)]);
 for(let i=0;i<q.length;i++){const {state,route}=q[i];if(state.won)return route;
 for(const d of dirs){const n=move(state,d),k=key(n);if(n!==state&&!seen.has(k)){seen.add(k);q.push({state:n,route:[...route,d]});}}}
 return null;
}
export function difficulty(g){const route=solve(g);return route===null?null:route.length;}
