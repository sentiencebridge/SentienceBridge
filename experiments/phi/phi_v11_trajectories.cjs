// Bounded symbolic discovery pilot, run with Node.
function phi(){
const P=97,M=x=>((x%P)+P)%P;let s=110031;const rand=()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)%P};
const inv=x=>{for(let k=1;k<P;k++)if(M(x*k)===1)return k;throw Error('singular')};
const features=(a,b)=>[1,a,b,M(a*a),M(a*b),M(b*b),M(a*a*a),M(a*a*b),M(a*b*b),M(b*b*b)];
function roll(w,initial,n){let z=initial.slice();while(z.length<n){let f=features(z.at(-1),z.at(-2));z.push(M(w.reduce((a,b,i)=>a+b*f[i],0)))}return z}
function fit(seqs){let mat=seqs.flatMap(z=>z.slice(2).map((v,i)=>[...features(z[i+1],z[i]),v])),row=0;for(let c=0;c<10;c++){let k=mat.findIndex((v,i)=>i>=row&&v[c]!==0);if(k<0)return null;[mat[row],mat[k]]=[mat[k],mat[row]];let q=inv(mat[row][c]);mat[row]=mat[row].map(v=>M(v*q));for(let j=0;j<mat.length;j++)if(j!==row){let t=mat[j][c];mat[j]=mat[j].map((v,i)=>M(v-t*mat[row][i]))}row++}if(mat.slice(row).some(v=>v[10]!==0))return null;return mat.slice(0,10).map(v=>v[10])}
const results=[];for(let group of ['cubic','corrupt','random']){let a={group,n:512,single:{accepted:0,exact:0,wrong:0},multi:{accepted:0,exact:0,wrong:0}};for(let i=0;i<a.n;i++){let w=features(0,0).map(rand);w[7]=1+rand()%96;let seqs=Array.from({length:3},()=>group==='random'?Array.from({length:10},rand):roll(w,[rand(),rand()],10));if(group==='corrupt')seqs[2][7]=M(seqs[2][7]+1);let init=[rand(),rand()],truth=group==='random'?Array.from({length:24},rand):roll(w,init,24);for(let [key,seq] of [['single',[seqs[0]]],['multi',seqs]]){let f=fit(seq);if(f){a[key].accepted++;let ok=roll(f,init,24).every((v,j)=>v===truth[j]);a[key].exact+=+ok;a[key].wrong+=+!ok}}}results.push(a)}
return {protocol:'phi-v11-multiple-trajectories-pilot',scope:'Known prime 97 and degree-three library, equal data budget not tested: 8 vs 24 transitions; new initial state and 22 future steps; exact full-rank solver, no neural discovery.',results};
}
console.log(JSON.stringify(phi(),null,2));
