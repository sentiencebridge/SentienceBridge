// Dedicated worker: model bytes and tokenizer are transferred in memory.
// No private asset URL, credentials, localStorage or server inference.
let ort=null,Tokenizer=null;
let session=null,tok=null,meta=null,busy=false;
const markers=['<query_start>','<query_end>','<end>','\nHuman:','\nGenesis:'];
export function formatRequest(context,question){
 if(typeof context!=='string'||typeof question!=='string'||!question.trim())throw Error('Question required');
 if(context.length+question.length>8192||markers.some(m=>context.includes(m)||question.includes(m)))throw Error('Invalid or excessive input');
 // Python strip() also includes four C0 separator characters and excludes BOM.
 const strip=s=>s.replace(/^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+|[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/g,'');
 if(!strip(question))throw Error('Question required');
 return 'Human: '+strip(context)+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+strip(question)+'<query_end>\nGenesis:';
}
async function init({model,tokenizer,manifest}){
 if(session||tok)throw Error('Already initialized');
 if(!(model instanceof ArrayBuffer)||!(tokenizer instanceof ArrayBuffer)||!Number.isInteger(manifest?.context)||manifest.context<32||manifest.context>512||!Number.isInteger(manifest.vocab)||manifest.vocab<2||manifest.vocab>65536||manifest.padding_id!==0||manifest.model_bytes!==model.byteLength)throw Error('Unapproved model metadata');
 meta=manifest;
 self.postMessage({type:'progress',stage:'runtime import'});
 ort=await import('./runtime/ort.min.mjs');
 self.postMessage({type:'progress',stage:'tokenizer import'});
 ({Tokenizer}=await import('./tokenizer-runtime/ENTRY.js'));
 self.postMessage({type:'progress',stage:'tokenizer initialization'});
 ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./runtime/',import.meta.url).href;
 const raw=new TextDecoder('utf-8',{fatal:true}).decode(tokenizer);
 const factory=Tokenizer.fromJson??Tokenizer.from_json??Tokenizer.fromString??Tokenizer.from_string;
 if(typeof factory!=='function')throw Error('Tokenizer loader unavailable');
 tok=await factory.call(Tokenizer,raw);
 self.postMessage({type:'progress',stage:'ONNX session initialization'});
 session=await ort.InferenceSession.create(new Uint8Array(model),{executionProviders:['wasm'],graphOptimizationLevel:'disabled'});
}
async function generate({context,question}){
 if(!session||!tok)throw Error('Model unavailable');
 const enc=await tok.encode(formatRequest(context,question));let ids;
 try{ids=Array.from(ArrayBuffer.isView(enc)||Array.isArray(enc)?enc:enc.ids??enc.get_ids?.()??enc.getIds?.());}finally{enc.free?.();}
 if(!ids.length||ids.length+24>meta.context||ids.some(i=>!Number.isInteger(i)||i<0||i>=meta.vocab))throw Error('Input exceeds context budget');
 const generated=[];let stopped=false,decoded='';
 for(let step=0;step<24;step++){
  const padded=new BigInt64Array(meta.context);
  ids.forEach((id,i)=>padded[i]=BigInt(id));
  const feeds={tokens:new ort.Tensor('int64',padded,[1,meta.context]),position:new ort.Tensor('int64',BigInt64Array.from([BigInt(ids.length-1)]),[1])};
  const result=await session.run(feeds);let next=0;
  try{
   const lp=result.logp.data;if(lp.length!==meta.vocab)throw Error('Unexpected output shape');
   for(let i=0;i<lp.length;i++){if(!Number.isFinite(lp[i]))throw Error('Nonfinite logits');if(lp[i]>lp[next])next=i;}
  }finally{for(const t of Object.values(result))t.dispose?.();for(const t of Object.values(feeds))t.dispose?.();}
  ids.push(next);generated.push(next);
  decoded=await tok.decode(Uint32Array.from(generated),true);
  if(['<end>','\nHuman:','\nGenesis:'].some(m=>decoded.includes(m))){stopped=true;break;}
 }
 return {answer:decoded.split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].trim(),generated_ids:generated,stopped,verified:false,engine:'Genesis browser CPU'};
}
self.onmessage=async({data})=>{
 const id=data?.id;
 if(busy){self.postMessage({id,error:'Busy'});return;}
 busy=true;
 try{
  if(data.type==='init'){await init(data);self.postMessage({id,ready:true});}
  else if(data.type==='generate')self.postMessage({id,result:await generate(data)});
  else throw Error('Unsupported request');
 }catch(e){self.postMessage({id,error:String(e.message??e)});}
 finally{busy=false;}
};
