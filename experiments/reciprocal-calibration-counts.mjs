// Exact distribution of audited correct counts, for a stationary verifier.
export function countWeights(n,p){
 if(!Number.isInteger(n)||n<0||n>32||!Number.isFinite(p)||p<0||p>1)throw Error('Invalid binomial parameters');
 let coeff=1;
 return Array.from({length:n+1},(_,k)=>{
  if(k>0)coeff=coeff*(n-k+1)/k;
  return coeff*p**k*(1-p)**(n-k);
 });
}
