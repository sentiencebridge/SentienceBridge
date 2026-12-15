function phi12(){
 const P=97,M=x=>((x%P)+P)%P;let s=120031;const rand=()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)%P};
 const inv=x=>{for(let k=1;k<P;k++)if(M(x*k)===1)return k;throw Error('singular')};
 const feat=(a,b)=>[1,a,b,M(a*a),M(a*b),M(b*b),M(a*a*a),M(a*a*b),M(a*b*b),M(b*b*b)];
 const next=(w,a,b)=>M(w.reduce((t,x,i)=>t+x*feat(a,b)[i],0));
 function roll(w,z,n){z=z.slice();while(z.length<n)z.push(next(w,z.at(-1),z.at(-2)));return z}
 function fit(seqs){let a=seqs.flatMap(z=>z.slice(2).map((v,i)=>[...feat(z[i+1],z[i]),v])),r=0;for(let c=0;c<10;c++){let k=a.findIndex((v,i)=>i>=r&&v[c]);if(k<0)return null;[a[k],a[r]]=[a[r],a[k]];let q=inv(a[r][c]);a[r]=a[r].map(v=>M(v*q));for(let j=0;j<a.length;j++)if(j!==r){let t=a[j][c];a[j]=a[j].map((v,i)=>M(v-t*a[r][i]))}r++}return a.slice(r).some(x=>x[10])?null:a.slice(0,10).map(x=>x[10])}
 const matches=(w,z)=>z.slice(2).every((v,i)=>next(w,z[i+1],z[i])===v);
 function consensus(z){const candidates=[];for(let i=0;i<z.length;i++){let w=fit(z.filter((_,j)=>j!==i));if(w&&z.filter(v=>matches(w,v)).length>=3&&!candidates.some(v=>v.join()===w.join()))candidates.push(w)}return candidates.length===1?candidates[0]:null}
 let rows=[];for(let group of ['clean','one_corrupt','two_corrupt','random']){let r={group,n:512,strict:{accepted:0,exact:0,wrong:0},consensus:{accepted:0,exact:0,wrong:0}};for(let i=0;i<r.n;i++){let w=feat(0,0).map(rand);w[7]=1+rand()%96;let z=Array.from({length:4},()=>group==='random'?Array.from({length:10},rand):roll(w,[rand(),rand()],10));if(group==='one_corrupt'||group==='two_corrupt')z[1][6]=M(z[1][6]+1);if(group==='two_corrupt')z[2][8]=M(z[2][8]+1);let init=[rand(),rand()],truth=group==='random'?null:roll(w,init,24).join();for(let [key,f] of [['strict',fit(z)],['consensus',consensus(z)]])if(f){r[key].accepted++;let ok=roll(f,init,24).join()===truth;r[key].exact+=+ok;r[key].wrong+=+!ok}}rows.push(r)}return {protocol:'phi-v12-consensus',scope:'Four equal-budget trajectories, known prime and cubic basis, one corrupt trajectory recoverable, two corrupt and random controls; test on fresh initial conditions; bounded symbolic not neural discovery.',rows}}
console.log(JSON.stringify(phi12(),null,2));
