import {strictJSON} from './strict-json-v53.mjs';
import {strictText} from './strict-text-v41.mjs';
import {verifyReview} from './inventory-verify-v58.mjs';
const ids=['report','expected','first','second','metadata'],el=id=>document.getElementById(id);let epoch=0;
function reset(){epoch++;el('status').textContent='';el('verify').disabled=false;}
for(const id of ids)el(id).addEventListener('change',reset);
el('clear').onclick=()=>{for(const id of ids)el(id).value='';reset();};
el('verify').onclick=async()=>{const v=++epoch;el('verify').disabled=true;el('status').textContent='';try{const files=ids.map(id=>el(id).files[0]);if(files.some((f,i)=>!f||f.size>(i===0?2000000:100000)))throw Error('Invalid files');const [r,e,a,b,m]=await Promise.all(files.map(strictText));strictJSON(m);const ok=await verifyReview(strictJSON(r),e,a,b,m);if(epoch===v)el('status').textContent=ok?'Matches recomputed report. Review only; source text integrity is not operator authentication.':'Mismatch: report not verified.';}catch{if(epoch===v)el('status').textContent='Invalid or incomplete input. Report not verified.';}finally{if(epoch===v)el('verify').disabled=false;}};
