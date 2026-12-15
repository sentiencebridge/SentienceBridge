// New bounded recurrence reasoning task, shared by both experimental hosts.
// Uses pinned PHI solver; does not claim compatibility with the prior affine or Hestia task.
const {createSolver}=require(process.argv[2]);
const host=process.argv[3];if(!['omega','kronos'].includes(host))throw Error('invalid host');
const {P,M,rand,families,goodDen,roll,select}=createSolver(host==='omega'?351061:351073);
function reason(task,enablePhi){
 if(task.kind!=='recurrence'||task.observations.length!==6||task.confirmation.length!==2)return null;
 const distribution=Array(P).fill(1);
 for(const z of task.observations)for(const x of z.slice(2))distribution[x]++;
 const sum=distribution.reduce((a,b)=>a+b,0);const base=distribution.map(x=>x/sum);
 if(!enablePhi)return {prob:base,accepted:false};
 const w=select(task.observations,task.confirmation,true);
 if(!w)return {prob:base,accepted:false};
 const forecast=roll(w,task.initial,task.horizon);if(!forecast)return {prob:base,accepted:false};
 const p=Array(P).fill(0);p[forecast.at(-1)]=1;return {prob:p,accepted:true};
}
const rows=[];
for(const group of ['quadratic','cubic','quartic','rational_b','sextic','rational_b_corrupt','conflicting','random']){
 const f=families.find(x=>x.name===(group==='rational_b_corrupt'?'rational_b':['conflicting','random'].includes(group)?'cubic':group));
 let n=0,baseBrier=0,phiBrier=0,baseExact=0,phiExact=0,accepted=0,wrong=0,unsupported=0,rejected=0;
 for(let i=0;i<8;i++){
  const w=Array(30).fill(0);for(let j=0;j<f.n;j++)w[j]=rand();w[f.n-1]=1+rand()%(P-1);if(f.d)w[f.d===2?29:28]=goodDen[rand()%goodDen.length];
  const z=Array.from({length:8},()=>group==='random'?Array.from({length:12},rand):roll(w,[rand(),rand()],12));
  if(group==='rational_b_corrupt'){z[1][6]=M(z[1][6]+1);z[2][8]=M(z[2][8]+1)}
  if(group==='conflicting'){const alt=w.slice();alt[0]=M(alt[0]+1);z[7]=roll(alt,[rand(),rand()],12)}
  const initial=[rand(),rand()],task={kind:'recurrence',observations:z.slice(0,6),confirmation:z.slice(6),initial,horizon:48};
  const a=reason(task,false),b=reason(task,true);
  if(['random','conflicting'].includes(group)){unsupported++;rejected+=+!b.accepted;continue}
  const truth=roll(w,initial,48).at(-1);const brier=p=>p.reduce((s,x,j)=>s+(x-Number(j===truth))**2,0);
  const argmax=p=>p.indexOf(Math.max(...p));n++;baseBrier+=brier(a.prob);phiBrier+=brier(b.prob);baseExact+=+(argmax(a.prob)===truth);phiExact+=+(argmax(b.prob)===truth);accepted+=+b.accepted;wrong+=+(b.accepted&&argmax(b.prob)!==truth);
 }
 rows.push({group,n,baseBrier,phiBrier,baseExact,phiExact,accepted,wrong,unsupported,rejected});
}
console.log(JSON.stringify({protocol:'host-recurrence-v1',host,rows,scope:'new explicitly routed finite-field recurrence task; pinned actual PHI solver versus empirical frequency baseline; independently confirmed trajectories; full 101-class Brier on supported cases; unsupported rejection separate; not legacy host benchmark or unrestricted discovery'}));
