import {report} from './inventory-engine-v15.mjs';
const el=id=>document.getElementById(id),ids=['expected','first','second','metadata'];let epoch=0;
el('clear').onclick=()=>{epoch++;for(const id of ids)el(id).value='';el('output').textContent='';el('run').disabled=false};
el('run').onclick=async()=>{const version=++epoch;el('run').disabled=true;el('output').textContent='';try{
 const files=ids.map(id=>el(id).files[0]);if(files.some(f=>!f||f.size>100000))throw Error('Missing or oversized file');
 const [e,a,b,m]=await Promise.all(files.map(f=>f.text()));const r=report(e,a,b,JSON.parse(m));if(epoch===version)el('output').textContent=JSON.stringify(r,null,2);
 }catch(e){if(epoch===version)el('output').textContent='Invalid or incomplete input';}finally{if(epoch===version)el('run').disabled=false}};
