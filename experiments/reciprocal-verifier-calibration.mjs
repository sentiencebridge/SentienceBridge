// Symmetric verifier correctness model; independently labeled calibration
// observations only. The predictive mean integrates a single future reading.
export function betaAccuracy(observations,a=2,b=2){
 if(!Array.isArray(observations)||observations.some(v=>typeof v!=='boolean')||!(a>0&&b>0&&Number.isFinite(a)&&Number.isFinite(b)))throw Error('Invalid calibration');
 const correct=observations.filter(Boolean).length;
 const alpha=a+correct,beta=b+observations.length-correct;
 return {n:observations.length,correct,alpha,beta,mean:alpha/(alpha+beta)};
}
