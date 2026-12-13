// Stable one-sided binomial lower tail, Bonferroni across fixed candidate rules.
export function binomialLow(n,x,p=.05){
 if(!Number.isInteger(n)||!Number.isInteger(x)||n<1||n>10000||x<0||x>n||!(p>0&&p<1))throw Error('invalid binomial');
 let logTerm=n*Math.log1p(-p),logSum=logTerm;
 for(let j=1;j<=x;j++){logTerm+=Math.log(n-j+1)-Math.log(j)+Math.log(p)-Math.log1p(-p);const m=Math.max(logSum,logTerm);logSum=m+Math.log(Math.exp(logSum-m)+Math.exp(logTerm-m));}
 return Math.min(1,Math.exp(logSum));
}
export function calibrateRules(probes,rules,{risk=.05,alpha=.05,min=100}={}){
 if(!Array.isArray(probes)||probes.length>10000||!Array.isArray(rules)||rules.length<1||rules.length>16)throw Error('bounds');
 for(let i=0;i<rules.length;i++){const a=probes.filter(rules[i]);if(a.length<min)continue;const wrong=a.filter(x=>x.correct===false).length;if(a.some(x=>typeof x.correct!=='boolean'))throw Error('missing labels');if(binomialLow(a.length,wrong,risk)<=alpha/rules.length)return i;}return null;
}
