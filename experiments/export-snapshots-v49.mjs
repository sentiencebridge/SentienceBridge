import {snapshot,verify} from './decision-snapshot-v49.mjs';
let seed=970049;const rand=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed/4294967296*n)};
for(let i=0;i<64;i++){const v=rand(5),r=[v,v,v],k=[null,0,1,2,3][rand(5)],a=Array.from({length:3},()=>({available:true,value:v}));const mode=rand(4);if(mode===1)r[2]=(v+1)%5;if(mode===2)a[rand(3)].available=false;if(mode===3)a[rand(3)].value=(v+1)%5;const s=snapshot('case-'+i,1,r,a,k);if(!verify(s,s.digest))throw Error('snapshot');console.log(JSON.stringify(s));}
