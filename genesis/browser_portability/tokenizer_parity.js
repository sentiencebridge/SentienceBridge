import {Tokenizer} from './tokenizer-runtime/ENTRY.js';
const output=document.getElementById('result');
async function run(){
 const [raw,rows]=await Promise.all([fetch('./tokenizer.json').then(r=>r.text()),fetch('./tokenizer_vectors.json').then(r=>r.json())]);
 const factory=Tokenizer.fromJson??Tokenizer.from_json??Tokenizer.fromString??Tokenizer.from_string;
 if(typeof factory!=='function')throw Error('No supported tokenizer JSON loader');
 const tok=await factory.call(Tokenizer,raw);
 try{
  let checked=0;
  for(const r of rows){
   const enc=await tok.encode(r.text);
   try{
    const rawIds=ArrayBuffer.isView(enc)||Array.isArray(enc)?enc:enc.ids??enc.get_ids?.()??enc.getIds?.();
    if(!rawIds||typeof rawIds[Symbol.iterator]!=='function')throw Error('Unknown encoding result shape');
    const ids=Array.from(rawIds);
    if(JSON.stringify(ids)!==JSON.stringify(r.ids))throw Error('Encode mismatch '+JSON.stringify(r.text));
    const arr=Uint32Array.from(ids);
    const decoded=await tok.decode(arr,true),special=await tok.decode(arr,false);
    if(decoded!==r.decoded||special!==r.with_special)throw Error('Decode mismatch '+JSON.stringify(r.text));
    checked++;
   }finally{enc.free?.();}
  }
  return {protocol:'genesis-browser-tokenizer-v1',matched_vectors:checked,caveat:'Exact Python versus real Chromium tokenizer parity on fixed fixtures, not exhaustive Unicode or arbitrary input proof.'};
 }finally{tok.free?.();}
}
run().then(r=>{output.textContent=JSON.stringify(r);output.dataset.status='pass';}).catch(e=>{output.textContent=String(e);output.dataset.status='fail';});
