const tokens=t=>String(t).toLowerCase().match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu)||[];
export function learnLanguage(model,text){
 model.rows??={};model.size??=0;
 for(const sentence of String(text).slice(0,2000).split(/[.!?\n]+/)){
 const words=tokens(sentence).slice(0,80);if(!words.length)continue;
 const seq=['^',...words,'$'];
 for(let i=0;i<seq.length-1;i++){const a=':'+seq[i],b=':'+seq[i+1];if(!Object.hasOwn(model.rows,a)){if(Object.keys(model.rows).length>=1000)continue;model.rows[a]={}}
 const row=model.rows[a];if(!Object.hasOwn(row,b)){if(model.size>=10000)continue;model.size++;row[b]=0}row[b]=Math.min(1000000,row[b]+1)}
 }
}
export function generate(model,seed='',rng=Math.random){
 const start=tokens(seed).at(-1);let current=start&&model.rows?.[':'+start]?start:'^';const out=current==='^'?[]:[current];
 for(let i=0;i<30;i++){const entries=Object.entries(model.rows?.[':'+current]||{});if(!entries.length)break;let r=rng()*entries.reduce((s,[,n])=>s+n,0);let next=entries.at(-1)[0];for(const [k,n] of entries){r-=n;if(r<0){next=k;break}}current=next.slice(1);if(current==='$')break;out.push(current)}
 const result=out.join(' ');return result?result[0].toUpperCase()+result.slice(1)+'.':'';
}
