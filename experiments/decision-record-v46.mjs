// Explicit decision record from the existing unanimity/anchor rule. No oracle truth input.
export function decide(reports,anchors,k){
 if(!Array.isArray(reports)||reports.length!==3||reports.some(x=>!Number.isInteger(x)||x<0||x>4)||!Array.isArray(anchors)||anchors.length!==3||anchors.some(x=>!x||typeof x.available!=='boolean'||!Number.isInteger(x.value)||x.value<0||x.value>4)||!(k===null||Number.isInteger(k)&&k>=0&&k<=3))throw Error('invalid evidence');
 const base={schema:'cognitive.decision.v46',required:k,authority:false};
 if(k===null)return {...base,accepted:false,reason:'no_policy',anchor:null};
 if(!reports.every(v=>v===reports[0]))return {...base,accepted:false,reason:'disagreement',anchor:null};
 for(let i=0;i<k;i++){
  if(!anchors[i].available)return {...base,accepted:false,reason:'missing',anchor:i+1};
  if(anchors[i].value!==reports[0])return {...base,accepted:false,reason:'conflict',anchor:i+1};
 }
 return {...base,accepted:true,reason:'agreement',anchor:k};
}
