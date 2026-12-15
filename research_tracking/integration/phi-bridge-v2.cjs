const {createSolver}=require(process.argv[2]);const {P,M,rand,families,goodDen,roll,select}=createSolver(Number(process.argv[3]));let rows=[];
for(const group of ['cubic','quartic','sextic','rational_b','rational_b_two_corrupt','conflicting_confirmation','random'])for(let i=0;i<8;i++){
 const family=group.startsWith('rational_b')?'rational_b':['quartic','sextic'].includes(group)?group:'cubic',f=families.find(x=>x.name===family),w=Array(30).fill(0);
 for(let j=0;j<f.n;j++)w[j]=rand();w[f.n-1]=1+rand()%(P-1);if(f.d)w[f.d===2?29:28]=goodDen[rand()%goodDen.length];
 let z=Array.from({length:8},()=>group==='random'?Array.from({length:12},rand):roll(w,[rand(),rand()],12));
 if(group==='rational_b_two_corrupt'){z[1][6]=M(z[1][6]+1);z[2][8]=M(z[2][8]+1)}
 if(group==='conflicting_confirmation'){let alt=w.slice();alt[0]=M(alt[0]+1);z[7]=roll(alt,[rand(),rand()],12)}
 const init=[rand(),rand()],supported=!['conflicting_confirmation','random'].includes(group),truth=supported?roll(w,init,30).at(-1):null;
 const predict=expanded=>{let v=select(z.slice(0,6),z.slice(6),expanded);return v?roll(v,init,30)?.at(-1)??null:null};
 rows.push({group,supported,truth,legacy:predict(false),expanded:predict(true)})
}
console.log(JSON.stringify(rows));