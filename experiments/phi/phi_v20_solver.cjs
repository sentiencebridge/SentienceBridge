function createSolver(seed){
 const P=101,M=x=>((x%P)+P)%P;let state=seed;const rand=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return(state>>>0)%P};
 const inv=Array.from({length:P},(_,x)=>{for(let k=1;k<P;k++)if(M(x*k)===1)return k;return 0});
 const powers=[];for(let d=0;d<=6;d++)for(let j=0;j<=d;j++)powers.push([d-j,j]);
 const feature=(a,b)=>powers.map(([i,j])=>M(a**i*b**j));
 const goodDen=Array.from({length:P-1},(_,i)=>i+1).filter(d=>Array.from({length:P},(_,a)=>M(1+d*a*a)).every(Boolean));
 const families=[{name:'quadratic',n:6,d:false},{name:'cubic',n:10,d:false},{name:'rational',n:10,d:true},{name:'quartic',n:15,d:false},{name:'quintic',n:21,d:false},{name:'sextic',n:28,d:false},{name:'rational_b',n:10,d:2}];
 const next=(w,a,b)=>{let den=M(1+w[28]*a*a+w[29]*b*b);return den?M(w.slice(0,28).reduce((t,x,i)=>t+x*feature(a,b)[i],0)*inv[den]):null};
 function roll(w,z,n,outside=false){z=z.slice();while(z.length<n){let a=z.at(-1),b=z.at(-2),v=next(w,a,b);if(v===null)return null;z.push(outside?M(v+a**7):v)}return z}
 function fit(seqs,f){let n=f.n+Number(!!f.d),a=seqs.flatMap(z=>z.slice(2).map((v,i)=>[...feature(z[i+1],z[i]).slice(0,f.n),...(f.d?[M(-v*(f.d===2?z[i]:z[i+1])**2)]:[]),v])),r=0;for(let c=0;c<n;c++){let k=a.findIndex((v,i)=>i>=r&&v[c]);if(k<0)return null;[a[k],a[r]]=[a[r],a[k]];let q=inv[a[r][c]];a[r]=a[r].map(v=>M(v*q));for(let j=0;j<a.length;j++)if(j!==r){let t=a[j][c];if(t)a[j]=a[j].map((v,i)=>M(v-t*a[r][i]))}r++}if(a.slice(r).some(x=>x[n]))return null;let coeff=a.slice(0,n).map(x=>x[n]),w=Array(30).fill(0);for(let i=0;i<f.n;i++)w[i]=coeff[i];if(f.d)w[f.d===2?29:28]=coeff[f.n];return [w[28],w[29]].some(x=>x&&!goodDen.includes(x))?null:w}
 const match=(w,z)=>z.slice(2).every((v,i)=>next(w,z[i+1],z[i])===v);
 const complexity=w=>w[29]?'rational_b':w[28]?'rational':w.slice(21,28).some(Boolean)?'sextic':w.slice(15,21).some(Boolean)?'quintic':w.slice(10,15).some(Boolean)?'quartic':w.slice(6,10).some(Boolean)?'cubic':'quadratic';
 function select(z,confirm,expanded){let candidates=new Map();for(let i=0;i<6;i++)for(let j=i+1;j<6;j++){let sub=z.filter((_,k)=>k!==i&&k!==j);for(let f of expanded?families:families.slice(0,6)){let w=fit(sub,f);if(w&&z.filter(v=>match(w,v)).length>=4)candidates.set(w.join(),w)}}let qualified=[...candidates.values()].filter(w=>confirm.every(v=>match(w,v)));return qualified.length===1?qualified[0]:null}
 return {P,M,rand,families,goodDen,roll,select};
}
module.exports={createSolver};
