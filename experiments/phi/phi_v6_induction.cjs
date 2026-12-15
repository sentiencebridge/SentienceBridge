console.log(JSON.stringify((function phi6(){
 let s=60031;const rnd=n=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s%n};
 const make=(r,z,n)=>{let a=z.slice();while(a.length<n)a.push(r.reduce((v,c,i)=>v+c*(i===r.length-1?1n:a[a.length-1-i]),0n));return a};
 const abs=x=>x<0n?-x:x;function gcd(a,b){a=abs(a);b=abs(b);while(b){let t=a%b;a=b;b=t}return a||1n}
 const rat=(n,d=1n)=>{if(!d)throw Error("zero denominator");const g=gcd(n,d)*(d<0n?-1n:1n);return [n/g,d/g]};
 const sub=(a,b)=>rat(a[0]*b[1]-b[0]*a[1],a[1]*b[1]),mul=(a,b)=>rat(a[0]*b[0],a[1]*b[1]),div=(a,b)=>rat(a[0]*b[1],a[1]*b[0]);
 function fit(z,k){let m=z.slice(k).map((v,i)=>[...z.slice(i,i+k).reverse(),1n,v].map(x=>rat(x)));let row=0;
 for(let c=0;c<=k;c++){let p=m.findIndex((x,i)=>i>=row&&x[c][0]!==0n);if(p<0)return null;[m[row],m[p]]=[m[p],m[row]];let q=m[row][c];m[row]=m[row].map(x=>div(x,q));for(let j=0;j<m.length;j++)if(j!==row){let v=m[j][c];m[j]=m[j].map((x,t)=>sub(x,mul(v,m[row][t])))}row++}
 if(m.slice(row).some(x=>x.at(-1)[0]!==0n))return null;let r=m.slice(0,row).map(x=>x.at(-1));if(r.some(x=>x[1]!==1n||abs(x[0])>32n))return null;r=r.map(x=>x[0]);return make(r,z.slice(0,k),z.length).every((x,i)=>x===z[i])?r:null}
 function predict(z,max){for(let k=1;k<=max;k++){let r=fit(z,k);if(r)return make(r,z.slice(-k),k+16).slice(k).join(",")}return null}
 const rows=[];
 for(const group of ["order_two","order_three","order_four","corrupt","quintic"]){let row={group,n:256,order2_exact:0,order4_exact:0,order4_accept:0,order4_wrong:0};for(let i=0;i<row.n;i++){let k=group==="order_two"?2:group==="order_three"?3:4;let r=Array.from({length:k+1},()=>BigInt(rnd(13)-6));if(r[k-1]===0n)r[k-1]=1n;let z=group==="quintic"?Array.from({length:30},(_,j)=>BigInt(j+i+1)**5n):make(r,Array.from({length:k},()=>BigInt(rnd(41)-20)),30);let prefix=z.slice(0,14),truth=z.slice(14).join(",");if(group==="corrupt")prefix[11]+=1n;const a=predict(prefix,2),b=predict(prefix,4);row.order2_exact+=+(a===truth);row.order4_exact+=+(b===truth);row.order4_accept+=+(b!==null);row.order4_wrong+=+(b!==null&&b!==truth)}rows.push(row)}
 return {protocol:"phi-v6-variable-order-exact-induction",scope:"bounded exact rational elimination, integer affine orders one to four, held future terms, no neural or unrestricted mathematical discovery",rows}
})(),null,2));
