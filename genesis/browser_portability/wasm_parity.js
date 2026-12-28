// Browser-side parity test. No Python inference API and no remote requests.
const output=document.getElementById('result');
async function run(){
 const [meta,fixtures]=await Promise.all([fetch('./manifest.json').then(r=>r.json()),fetch('./fixtures.json').then(r=>r.json())]);
 ort.env.wasm.numThreads=1;
 ort.env.wasm.wasmPaths=new URL('./runtime/',location.href).href;
 const start=performance.now();
 const session=await ort.InferenceSession.create('./genesis.onnx',{executionProviders:['wasm'],graphOptimizationLevel:'disabled'});
 const loadMs=performance.now()-start;
 const cases=[];let checked=0;
 for(const fixture of fixtures){
  const ids=fixture.prompt_ids.slice(),generated=[];const t=performance.now();
  for(const expected of fixture.vectors){
   if(JSON.stringify(ids)!==JSON.stringify(expected.ids))throw Error('Prefix mismatch');
   const padded=new BigInt64Array(meta.context);
   ids.forEach((id,i)=>padded[i]=BigInt(id));
   const result=await session.run({tokens:new ort.Tensor('int64',padded,[1,meta.context]),position:new ort.Tensor('int64',BigInt64Array.from([BigInt(ids.length-1)]),[1])});
   const logp=result.logp.data;let next=0;
   for(let i=0;i<logp.length;i++){if(!Number.isFinite(logp[i]))throw Error('Nonfinite logits');if(logp[i]>logp[next])next=i;}
   if(next!==expected.next)throw Error('Token mismatch at step '+checked);
   generated.push(next);ids.push(next);checked++;
  }
  if(JSON.stringify(generated)!==JSON.stringify(fixture.generated_ids))throw Error('Generation mismatch');
  cases.push({question:fixture.question,matched_tokens:generated.length,elapsed_ms:Math.round(performance.now()-t)});
 }
 await session.release();
 return {protocol:'genesis-browser-wasm-parity-v1',matched_tokens:checked,load_ms:Math.round(loadMs),cases,caveat:'Pretokenized fixtures only. Actual single-threaded browser WASM inference; text tokenizer and interactive decoding still require separate parity tests.'};
}
run().then(report=>{output.textContent=JSON.stringify(report);output.dataset.status='pass';}).catch(e=>{output.textContent=String(e);output.dataset.status='fail';});
