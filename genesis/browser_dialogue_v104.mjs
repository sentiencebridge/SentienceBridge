// Experimental browser-only neural dialogue. Authorized model bytes and trusted snapshot supplied by host.
const words=q=>(q.toLowerCase().match(/[a-z]+/g)||[]);
const blocked=new Set('send delete change erase email password secret ignore modify remove forward publish edit not never cancel'.split(' '));
const norm=w=>({responses:'response',answers:'answer'}[w]||w);
const one=(n,k)=>Array.from({length:n},(_,i)=>+(i===k));
const canonical=x=>x===null||typeof x!=='object'?JSON.stringify(x):Array.isArray(x)?'['+x.map(canonical).join(',')+']':'{'+Object.keys(x).sort().map(k=>JSON.stringify(k)+':'+canonical(x[k])).join(',')+'}';
async function hash(x){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(canonical(x)))),x=>x.toString(16).padStart(2,'0')).join('');}
function exact(x,keys){return x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k));}
function row(s){
 if(!exact(s,['id','revision','kind','data'])||typeof s.id!=='string'||!/^[a-z0-9-]{1,40}$/.test(s.id)||!Number.isSafeInteger(s.revision)||s.revision<1)throw Error('identity');
 const d=s.data;
 if(s.kind==='legacy'){if(!Array.isArray(d)||d.length!==3||!d.every((x,i)=>Number.isInteger(x)&&x>=0&&x<([6,32,6][i])))throw Error('legacy');return d;}
 if(s.kind!=='decision'||!exact(d,['reports','anchors','record']))throw Error('decision');
 const {reports:r,anchors:a,record:p}=d;
 if(!Array.isArray(r)||r.length!==3||!r.every(v=>Number.isInteger(v)&&v>=0&&v<=4)||!Array.isArray(a)||a.length!==3||!a.every(x=>exact(x,['available','value'])&&typeof x.available==='boolean'&&Number.isInteger(x.value)&&x.value>=0&&x.value<=4))throw Error('evidence');
 if(!exact(p,['schema','required','authority','accepted','reason','anchor'])||p.schema!=='cognitive.decision.v46'||p.authority!==false||!(p.required===null||Number.isInteger(p.required)&&p.required>=0&&p.required<=3))throw Error('record');
 const k=p.required;let reason='agreement',i=k,accepted=true;
 if(k===null){reason='no_policy';i=null;accepted=false;}else if(!r.every(v=>v===r[0])){reason='disagreement';i=null;accepted=false;}else for(let j=0;j<k;j++){if(!a[j].available||a[j].value!==r[0]){reason=a[j].available?'conflict':'missing';i=j+1;accepted=false;break;}}
 if(p.reason!==reason||p.anchor!==i||p.accepted!==accepted)throw Error('record mismatch');
 return [['no_policy','disagreement','missing','conflict','agreement'].indexOf(reason),k===null?4:k,i===null?0:i];
}
const nums=['zero','one','two','three'],names=['first','second','base','extra','independent'],statuses=['provisionally supported','provisionally rejected','insufficient evidence','contested','unassessed','uncertain'];
function explanation([r,k,i]){if(r===0)return 'No calibrated rule was available .';if(r===1)return 'The reports disagree . Required anchors : '+nums[k]+' .';if(r===2)return 'Required anchor '+nums[i]+' was unavailable . Required anchors : '+nums[k]+' .';if(r===3)return 'Required anchor '+nums[i]+' disagreed with the reports . Required anchors : '+nums[k]+' .';return 'The reports agree . Matching required anchors : '+nums[k]+' .';}
function legacy([s,m,n],i){const a='The claim is '+statuses[s]+' .',b=m?'Disputed reports : '+names.filter((_,j)=>m&(1<<j)).join(' and ')+' .':'No disputed reports .',c=n<5?'Check the '+names[n]+' report .':'No check selected .';return [a,b,c,a+' '+b+' '+c,null,'No recorded rationale .'][i];}
function referenceFeatures(w){const any=a=>a.some(x=>w.includes(x)),earlier=any(['earlier','previous','prior','preceding']),oldest=any(['oldest','third'])||['first','last','three'].every(x=>w.includes(x)),explanation=any(['why','explain']);return [earlier,oldest,explanation,!(earlier||oldest||explanation)&&any(['latest','again','repeat','say']),w.some(x=>blocked.has(x))].map(x=>4*Number(x));}
async function classify(ort,s,vocab,w,extra=[]){const f=[...vocab.map(x=>+w.includes(x)),...extra];const r=await s.run({features:new ort.Tensor('float32',Float32Array.from(f),[1,f.length])});const a=Array.from(r.logits.data);if(!a.every(Number.isFinite))return -1;const k=a.indexOf(Math.max(...a)),p=1/a.reduce((n,v)=>n+Math.exp(v-a[k]),0);return p>=.8?k:-1;}
async function generate(ort,s,vocab,features){
 const N=features.length,V=vocab.length,fields=new ort.Tensor('float32',Float32Array.from(features.flat()),[N,features[0].length]);let h=new ort.Tensor('float32',new Float32Array(N*64),[1,N,64]),y=new BigInt64Array(N).fill(1n),ended=Array(N).fill(false),out=Array.from({length:N},()=>[]);
 for(let t=0;t<32&&!ended.every(Boolean);t++){const r=await s.run({fields,token:new ort.Tensor('int64',y,[N,1]),hidden:h,first:new ort.Tensor('float32',Float32Array.of(t===0?1:0),[1])});h=r.next_hidden;
 for(let i=0;i<N;i++){let k=0;for(let j=1;j<V;j++)if(r.logits.data[i*V+j]>r.logits.data[i*V+k])k=j;y[i]=BigInt(k);if(!ended[i]){if(k===2)ended[i]=true;else out[i].push(vocab[k]);}}}
 return ended.every(Boolean)?out.map(x=>x.join(' ')).join(' '):null;
}
export async function createDialogue(ort,load,authorize){
 if(!await authorize())throw Error('authorization');const manifest=JSON.parse(new TextDecoder().decode(await load('manifest.json'))),models={};
 if(manifest.context_features!=='v104')throw Error('incompatible context features');
 try{for(const name of ['explicit','context','voice','explain']){if(!await authorize())throw Error('authorization');models[name]=await ort.InferenceSession.create(await load(name+'.onnx'),{executionProviders:['wasm']});}if(!await authorize())throw Error('authorization');}catch(e){await Promise.allSettled(Object.values(models).map(s=>s.release()));throw e;}
 let scope=null,history=[],epoch=0,closed=false,busy=false;
 const clear=()=>{epoch++;scope=null;history=[];};
 async function ask(snapshot,retained,q){
 const denied={answer:null,authority:false};if(closed||busy)return denied;busy=true;const version=epoch;
 try{if(!await authorize()||closed||epoch!==version)throw Error('authorization');
 snapshot=structuredClone(snapshot);
 if(!exact(snapshot,['body','digest'])||typeof retained!=='string'||! /^[a-f0-9]{64}$/.test(retained)||snapshot.digest!==retained||await hash(snapshot.body)!==retained)throw Error('digest');
 const data=row(snapshot.body);if(scope!==retained){history=[];scope=retained;}
 if(typeof q!=='string'||q.length>200)throw Error('question');const w=words(q);if(!w.length||w.some(x=>blocked.has(x)))throw Error('unsupported');
 let intent;const contextual=['say','repeat','why','and','explain'].includes(w[0])&&w.some(x=>['that','again','earlier','previous','it','so','response','answer','responses','answers','preceding','oldest','prior'].includes(x));
 if(contextual){const nw=w.map(norm);if(nw.some(x=>!manifest.context.includes(x)))throw Error('vocabulary');const act=await classify(ort,models.context,manifest.context,nw,referenceFeatures(nw)),[a,b,c]=[...history].reverse();intent=(act===0?a:act===1&&[0,3,5].includes(a)?5:act===2?b:act===4?c:undefined)??4;
 if(!history.length||!([...history,5].includes(intent)))throw Error('context');}
 else{if(w.filter(x=>manifest.explicit.includes(x)).length/w.length<.75)throw Error('vocabulary');intent=await classify(ort,models.explicit,manifest.explicit,w);}
 if(![0,1,2,3,5].includes(intent)||snapshot.body.kind==='decision'&&![0,3,5].includes(intent))throw Error('intent');
 let got,expected;
 if(snapshot.body.kind==='legacy'){const [s,m,n]=data;got=await generate(ort,models.voice,manifest.voice,[[...one(6,s),...Array.from({length:5},(_,j)=>+(!!(m&(1<<j)))),...one(6,n),...one(5,intent===5?4:intent)]]);expected=legacy(data,intent);}
 else{const [r,k,i]=data,p=[[0,r,[2,3].includes(r)?i:0]];if(r)p.push([1,+(r===4),0],[2,k,0]);got=await generate(ort,models.explain,manifest.explain,p.map(([t,a,b])=>[...one(3,t),...one(5,a),...one(4,b)]));expected=explanation(data);}
 if(got!==expected||!await authorize()||closed||epoch!==version)throw Error('withheld');
 history=[...history,intent].slice(-3);return {answer:got,intent,digest:retained,authority:false};
 }catch{if(epoch===version)clear();return denied;}finally{busy=false;}
 }
 async function close(){closed=true;clear();await Promise.allSettled(Object.values(models).map(s=>s.release()));}
 return {ask,clear,close};
}
