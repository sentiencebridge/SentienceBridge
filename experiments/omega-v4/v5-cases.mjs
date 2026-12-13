import {world,study,transfer,pairs,permutations} from './world.mjs';
import {learn} from './learner.mjs';
const cases=[];
for(let a=0;a<6;a++)for(let b=0;b<6;b++){
 const phases=[b,(b+1)%6].map((bb,i)=>{
  const w=world(a,bb),r=learn(w,{strategy:'information',seed:1});
  if(r.observations.length!==12||r.observations.some(o=>!study.includes(o.door)))throw Error('study boundary');
  const truth=transfer.map(d=>3*permutations[a][pairs[d][0]]+permutations[bb][pairs[d][1]]);
  return {phase:i,observations:r.observations,truth};
 });
 cases.push({id:a*6+b,phases});
}
console.log(JSON.stringify(cases));
