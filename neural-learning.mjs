// Online skip-gram embeddings with negative sampling, trained locally.
const D=12, LIMIT=512;
const sigmoid=x=>1/(1+Math.exp(-Math.max(-20,Math.min(20,x))));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
export function train(net,words,rng=Math.random){
 net.words??=[];net.input??=[];net.output??=[];net.steps??=0;net.loss??=null;
 const ids=words.map(w=>{let i=net.words.indexOf(w);if(i<0&&net.words.length<LIMIT){i=net.words.length;net.words.push(w);net.input.push(Array.from({length:D},()=> (rng()-.5)/D));net.output.push(Array(D).fill(0))}return i});
 let loss=0,n=0;
 function update(a,b,y){const u=net.input[a],v=net.output[b],p=sigmoid(dot(u,v)),g=.05*(y-p);for(let k=0;k<D;k++){const old=u[k];u[k]+=g*v[k];v[k]+=g*old}loss-=Math.log(Math.max(1e-9,y?p:1-p));n++}
 for(let i=0;i<ids.length;i++)for(let j=i+1;j<Math.min(ids.length,i+4);j++){const a=ids[i],b=ids[j];if(a<0||b<0||a===b)continue;for(const [x,y] of [[a,b],[b,a]]){update(x,y,1);for(let k=0;k<3;k++){const z=Math.floor(rng()*net.words.length);if(z!==y&&z!==x)update(x,z,0)}}}
 net.steps+=n;if(n)net.loss=loss/n;return net;
}
export function predict(net,word){const i=(net.words||[]).indexOf(word);if(i<0)return [];return net.words.map((w,j)=>({word:w,score:sigmoid(dot(net.input[i],net.output[j]))})).filter(x=>x.word!==word).sort((a,b)=>b.score-a.score).slice(0,10)}
