import {decide} from './decision-record-v46.mjs';
let seed=944001;const rand=n=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return Math.floor(seed/4294967296*n)};
for(let i=0;i<256;i++){const v=rand(5),r=[v,v,v],k=[null,0,1,2,3][rand(5)],a=Array.from({length:3},()=>({available:true,value:v}));const mode=rand(4);if(mode===1)r[2]=(v+1)%5;if(mode===2)a[rand(3)].available=false;if(mode===3)a[rand(3)].value=(v+1)%5;console.log(JSON.stringify({reports:r,anchors:a,record:decide(r,a,k)}));}
