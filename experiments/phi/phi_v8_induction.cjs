console.log(JSON.stringify((function phi8(){
 let s=80031;const rnd=n=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s%n};
 const make=(r,z,n)=>{let a=z.slice();while(a.length<n)a.push(r.reduce((v,c,i)=>v+c*(i===r.length-1?1n:a[a.length-1-i]),0n));return a};
 const abs=x=>x<0n?-x:x;function gcd(a,b){a=abs(a);b=abs(b);while(b){let t=a%b;a=b;b=t}return a||1n}
 const rat=(n,d=1n)=>{if(!d)throw Error("zero denominator");const g=gcd(n,d)*(d<0n?-1n:1n);return [n/g,d/g]};
 const sub=(a,b)=>rat(a[0]*b[1]-b[0]*a[1],a[1]*b[1]),mul=(a,b)=>rat(a[0]*b[0],a[1]*b[1]),div=(a,b)=>rat(a[0]*b[1],a[1]*b[0]);
 function fit(z,k,phase=null,period=2){let m=z.slice(k).map((v,i)=>[...z.slice(i,i+k).reverse(),1n,v].map(x=>rat(x))).filter((_,i)=>phase===null||(i+k)%period===phase);let row=0;
 for(let c=0;c<=k;c++){let p=m.findIndex((x,i)=>i>=row&&x[c][0]!==0n);if(p<0)return null;[m[row],m[p]]=[m[p],m[row]];let q=m[row][c];m[row]=m[row].map(x=>div(x,q));for(let j=0;j<m.length;j++)if(j!==row){let v=m[j][c];m[j]=m[j].map((x,t)=>sub(x,mul(v,m[row][t])))}row++}
 if(m.slice(row).some(x=>x.at(-1)[0]!==0n))return null;let r=m.slice(0,row).map(x=>x.at(-1));if(r.some(x=>x[1]!==1n||abs(x[0])>32n))return null;r=r.map(x=>x[0]);return z.slice(k).every((v,i)=>phase!==null&&(i+k)%period!==phase||r.reduce((sum,c,j)=>sum+c*(j===k?1n:z[i+k-1-j]),0n)===v)?r:null}
 function predict(z,max){for(let k=1;k<=max;k++){let r=fit(z,k);if(r)return make(r,z.slice(-k),k+16).slice(k).join(",")}return null}
 function alternate(r,z,n){let a=z.slice(),k=r[0].length-1;while(a.length<n){let c=r[a.length%r.length];a.push(c.reduce((v,q,i)=>v+q*(i===k?1n:a[a.length-1-i]),0n))}return a}
 function candidate(z,maxPeriod){let a=predict(z,4);if(a!==null)return a;for(let period=2;period<=maxPeriod;period++)for(let k=1;k<=2;k++){let r=Array.from({length:period},(_,phase)=>fit(z,k,phase,period));if(r.every(Boolean)&&alternate(r,z.slice(0,k),z.length).every((x,i)=>x===z[i]))return alternate(r,z,z.length+16).slice(z.length).join(",")}return null}
 const rows=[];
 for(const group of ["stationary","alternate_two","period_three","period_four","corrupt","quintic"]){let row={group,n:128,control_exact:0,candidate_exact:0,candidate_accept:0,candidate_wrong:0};for(let i=0;i<row.n;i++){let k=2,period=group==="period_three"?3:group==="period_four"?4:2;let r=Array.from({length:period},()=>Array.from({length:k+1},()=>BigInt(rnd(9)-4)));for(const c of r)if(c[k-1]===0n)c[k-1]=1n;if(group==="stationary")r[1]=r[0];let z=group==="quintic"?Array.from({length:56},(_,j)=>BigInt(i+j+1)**5n):alternate(r,Array.from({length:k},()=>BigInt(rnd(41)-20)),56);let prefix=z.slice(0,40),truth=z.slice(40).join(",");if(group==="corrupt")prefix[35]+=1n;let a=candidate(prefix,2),b=candidate(prefix,4);row.control_exact+=+(a===truth);row.candidate_exact+=+(b===truth);row.candidate_accept+=+(b!==null);row.candidate_wrong+=+(b!==null&&b!==truth)}rows.push(row)}
 return {protocol:"phi-v8-variable-period",scope:"exact symbolic phase-conditioned affine order one/two; period two control versus periods up to four; held future terms; not neural discovery",rows}
})(),null,2));
