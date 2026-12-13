import {readFileSync,writeFileSync} from 'node:fs';
import {createHash,generateKeyPairSync,sign} from 'node:crypto';
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const {verifyApproval}=await import(pathToFileURL(process.argv[2]).href);
const root=process.argv[3],bundle=JSON.parse(readFileSync(root+'/library.json'));
const states=[];for(let a=0;a<5;a++)for(let b=0;b<5;b++)for(let c=0;c<5;c++)states.push([a,b,c]);
function apply(op,[a,b,c]){switch(op){case'inc':return[(a+1)%5,b,c];case'scale':return[a,2*b%5,c];case'rotate':return[b,c,a];case'mix':return[a,(a+b)%5,c];case'reverse':return[c,b,a];case'shift':return[a,b,(b+c+1)%5];default:throw Error('unknown primitive')}}
function stable(x){if(Array.isArray(x))return '['+x.map(stable).join(',')+']';if(x&&typeof x==='object')return '{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+stable(x[k])).join(',')+'}';return JSON.stringify(x)}
function valid(c){try{return c.ops.length>=2&&c.ops.length<=3&&c.table.length===125&&states.every((s,i)=>{const [a,b,d]=c.ops.reduce((v,op)=>apply(op,v),s);return c.table[i]===25*a+5*b+d})}catch{return false}}
const {privateKey,publicKey}=generateKeyPairSync('ed25519');let passed=0,bad=0;const approved={};
for(const g of bundle.groups){approved[g.seed]=[];for(const c of g.concepts){
 assert(valid(c));const broken=structuredClone(c);broken.table[0]=(broken.table[0]+1)%125;assert(!valid(broken));bad++;
 const digest=createHash('sha256').update(stable(c)).digest('hex');
 const r={id:c.id,scope:'prometheus-v1:'+g.seed,digest,expires:30};r.signature=sign(null,Buffer.from(JSON.stringify([r.id,r.scope,r.digest,r.expires])),privateKey).toString('base64');
 assert(verifyApproval(r,publicKey,r,20));passed++;
 assert(!verifyApproval({...r,digest:'0'.repeat(64)},publicKey,r,20));bad++;
 assert(!verifyApproval(r,publicKey,{...r,scope:'other'},20));bad++;
 assert(!verifyApproval(r,publicKey,r,31));bad++;
 approved[g.seed].push({id:c.id,digest});
}}
writeFileSync(root+'/approved.json',JSON.stringify(approved));console.log(JSON.stringify({protocol:'prometheus-v1-ethos',passed,rejected:bad,scope:'independent finite-domain interpreter, ephemeral test signatures, no deployment authority'}));
