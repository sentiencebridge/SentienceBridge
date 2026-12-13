import {chromium} from 'playwright';import {test} from 'node:test';import assert from 'node:assert/strict';import {readFile} from 'node:fs/promises';import {join} from 'node:path';
test('actual Chromium learned direction and history address parity',async()=>{
 const browser=await chromium.launch();try{
  const page=await browser.newPage();const origin='https://semantic.example';
  await page.route('**/*',async route=>{let u=new URL(route.request().url());if(u.origin!==origin)return route.abort();if(u.pathname==='/')return route.fulfill({contentType:'text/html',body:'<!doctype html><script src="/ort.min.js"></script>'});const n=u.pathname.slice(1);
   let f;if(['direction.json','direction.onnx'].includes(n))f=join(process.env.MODEL_DIR,n);else if(n==='directional_parser_v101.mjs')f=join(process.cwd(),'integration',n);else if(/^ort[\w.-]+\.(js|mjs|wasm)$/.test(n))f=join(process.cwd(),'node_modules/onnxruntime-web/dist',n);else return route.abort();
   return route.fulfill({body:await readFile(f),contentType:n.endsWith('.wasm')?'application/wasm':n.endsWith('.json')?'application/json':n.endsWith('.onnx')?'application/octet-stream':'text/javascript'});});
  await page.goto(origin);
  const result=await page.evaluate(async()=>{
   const {tokens,parseDirection,address}=await import('/directional_parser_v101.mjs');
   ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='/';
   const {vocab,rows}=await (await fetch('/direction.json')).json(),s=await ort.InferenceSession.create('/direction.onnx',{executionProviders:['wasm']});
   let matched=0,resolved=0;
   for(const r of rows){if(JSON.stringify(tokens(r.q,vocab))!==JSON.stringify(r.tokens))continue;const out=await parseDirection(ort,s,r.q,vocab);if(JSON.stringify(out)===JSON.stringify(r.expected))matched++;
    for(let n=0;n<=8;n++){const [a,i,d]=r.expected;const want=i>=n?null:[a,d===0?i:n-i-1];if(JSON.stringify(address(out,n))===JSON.stringify(want))resolved++;}
   }await s.release();return {total:rows.length,matched,resolved,negative:['send answer number 3 from the end','repeat answer number 9 from the start','repeat answer number end from the end'].every(q=>tokens(q,vocab)===null)};
  });
  assert.equal(result.total,605);assert.equal(result.resolved,5445);assert.equal(result.matched,result.total);assert.ok(result.negative);console.log(JSON.stringify({protocol:'integration-direction-v101',...result,authority:false,caveat:'Actual Chromium WASM semantic parser; no arbitrary explanation generation.'}));
 }finally{await browser.close();}
});
