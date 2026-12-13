import {chromium} from 'playwright';import {test} from 'node:test';import assert from 'node:assert/strict';import {readFile} from 'node:fs/promises';import {join} from 'node:path';
test('actual Chromium semantic token and learned output parity',async()=>{
 const browser=await chromium.launch();try{
  const page=await browser.newPage();const origin='https://semantic.example';
  await page.route('**/*',async route=>{let u=new URL(route.request().url());if(u.origin!==origin)return route.abort();if(u.pathname==='/')return route.fulfill({contentType:'text/html',body:'<!doctype html><script src="/ort.min.js"></script>'});const n=u.pathname.slice(1);
   let f;if(['semantic.json','semantic.onnx'].includes(n))f=join(process.env.MODEL_DIR,n);else if(/^ort[\w.-]+\.(js|mjs|wasm)$/.test(n))f=join(process.cwd(),'node_modules/onnxruntime-web/dist',n);else return route.abort();
   return route.fulfill({body:await readFile(f),contentType:n.endsWith('.wasm')?'application/wasm':n.endsWith('.json')?'application/json':n.endsWith('.onnx')?'application/octet-stream':'text/javascript'});});
  await page.goto(origin);
  const result=await page.evaluate(async()=>{
   ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='/';
   const {vocab,rows}=await (await fetch('/semantic.json')).json(),s=await ort.InferenceSession.create('/semantic.onnx',{executionProviders:['wasm']});
   const tokens=q=>{if(typeof q!=='string'||q.length>200||!/^(?:please )?(?:repeat|recall|quote|explain|clarify|interpret) (?:the |your )?(?:(?:[a-z]+|[1-8]) most recent (?:answer|response)|(?:answer|response) number (?:[a-z]+|[1-8]) from the end)(?: again)?$/.test(q.toLowerCase().trim()))return null;const w=q.toLowerCase().trim().split(/\s+/),x=w.map(t=>vocab.indexOf(t)+1);if(x.includes(0)||x.length>16)return null;return [...x,...Array(16-x.length).fill(0)];};
   let matched=0;
   for(const r of rows){const x=tokens(r.q);if(JSON.stringify(x)!==JSON.stringify(r.tokens))continue;const p=await s.run({tokens:new ort.Tensor('int64',BigInt64Array.from(x,BigInt),[1,16])});
    const select=t=>{const a=Array.from(t.data),k=a.indexOf(Math.max(...a));return 1/a.reduce((n,v)=>n+Math.exp(v-a[k]),0)>=.8?k:null;};
    if(JSON.stringify([select(p.operation),select(p.address)])===JSON.stringify(r.expected))matched++;
   }await s.release();return {total:rows.length,matched,negative:['send the fifth most recent answer','explain the ninth most recent response'].every(q=>tokens(q)===null)};
  });
  assert.equal(result.total,180);assert.equal(result.matched,result.total);assert.ok(result.negative);console.log(JSON.stringify({protocol:'integration-semantic-v96',...result,authority:false,caveat:'Actual Chromium WASM semantic parser; no arbitrary explanation generation.'}));
 }finally{await browser.close();}
});
