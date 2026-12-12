import {strictJSON} from './strict-json-v53.mjs';
import {strictText} from './strict-text-v41.mjs';
import {provenanceReview as report} from './inventory-provenance-v54.mjs';
import {queue} from './inventory-review-v19.mjs';
const el=id=>document.getElementById(id),ids=['expected','first','second','metadata'];let epoch=0,activeItems=[],activeReport=null;let locations=new Map();
function resetFilter(){locations.clear();activeItems=[];activeReport=null;el('export').disabled=true;el('review-search').value='';el('review-search').disabled=true;el('reason-filter').value='all';el('reason-filter').disabled=true;el('visible-count').textContent='';}
function refresh(){const f=el('reason-filter').value;const q=el('review-search').value.trim().toLowerCase();const items=activeItems.filter(x=>(f==='all'||x.reason===f)&&(!q||x.product.toLowerCase().includes(q)||x.serial.toLowerCase()===q));showTable(items);el('visible-count').textContent=items.length+' of '+activeItems.length+' review items shown';}
el('reason-filter').onchange=refresh;el('review-search').oninput=refresh;
el('export').onclick=()=>{if(!activeReport)return;const blob=new Blob([JSON.stringify(activeReport,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);try{const a=document.createElement('a');a.href=url;a.download='inventory-review.json';a.click();}finally{setTimeout(()=>URL.revokeObjectURL(url),1000);}};
function clearTable(){el('review-rows').replaceChildren();el('review-table').hidden=true;}
function showTable(items){clearTable();for(const item of items){const tr=document.createElement('tr');const l=locations.get(item.product+'|'+item.serial);for(const value of [item.product,item.serial,item.reason.replaceAll('_',' '),...['expected','first','second'].map(k=>l?.[k]?.join(', ')||'—')]){const td=document.createElement('td');td.textContent=value;tr.append(td);}el('review-rows').append(tr);}el('review-table').hidden=items.length===0;}

// A changed file invalidates both displayed and in-flight reports.
for(const id of ids)el(id).addEventListener('change',()=>{epoch++;el('output').textContent='';el('summary').textContent='';el('input-error').textContent='';clearTable();resetFilter();el('run').disabled=false;});
el('clear').onclick=()=>{epoch++;for(const id of ids)el(id).value='';el('output').textContent='';el('summary').textContent='';el('input-error').textContent='';clearTable();resetFilter();el('run').disabled=false};
function demoData(){
 const head='product,serial,location\n';
 const data={expected:head+'P1,001,A\nP1,002,B\n',first:head+'P1,001,A\n',second:head+'P1,001,A\nP1,003,B\n',metadata:JSON.stringify({first:{snapshot:'DEMO',session:'1',counter:'A',covered:['A','B']},second:{snapshot:'DEMO',session:'2',counter:'B',covered:['A','B']}})};
 return data;
}
el('template').onclick=()=>{const k=el('template-type').value;if(!ids.includes(k))return;const blob=new Blob([demoData()[k]],{type:'text/plain'});const url=URL.createObjectURL(blob);try{const a=document.createElement('a');a.href=url;a.download='sample-'+k+(k==='metadata'?'.json':'.csv');a.click();}finally{setTimeout(()=>URL.revokeObjectURL(url),1000);}};
el('demo').onclick=()=>{el('clear').click();const data=demoData();
 for(const id of ids){const dt=new DataTransfer();dt.items.add(new File([data[id]],'demo-'+id+(id==='metadata'?'.json':'.csv'),{type:'text/plain'}));el(id).files=dt.files;el(id).dispatchEvent(new Event('change'));}
 el('summary').textContent='Synthetic example loaded. Select Compare counts to review.';
};
el('run').onclick=async()=>{const version=++epoch;el('run').disabled=true;el('output').textContent='';el('summary').textContent='';el('input-error').textContent='';clearTable();resetFilter();try{
 const files=ids.map(id=>el(id).files[0]);const names=['Expected CSV','First count CSV','Second count CSV','Count metadata JSON'];const missing=files.findIndex(f=>!f);if(missing>=0){el('input-error').textContent='Choose '+names[missing]+'.';throw Error('Missing file');}const large=files.findIndex(f=>f.size>100000);if(large>=0){el('input-error').textContent=names[large]+' exceeds 100,000 bytes.';throw Error('Oversized file');}
 const [e,a,b,m]=await Promise.all(files.map(strictText));strictJSON(m);const r=await report(e,a,b,m);if(epoch===version){if(r.status==='review_coverage_conflict'){el('output').textContent='Coverage conflict: an observed location is not declared covered. No report generated.';el('input-error').textContent='Review count metadata and observed locations.';return;}locations=new Map(r.rows.map(row=>[row.product+'|'+row.serial,row.locations]));const items=queue(r).items;activeItems=items;el('reason-filter').disabled=false;el('review-search').disabled=false;refresh();activeReport={...r,review_queue:items};el('export').disabled=r.status!=='review_only';el('output').textContent=JSON.stringify(activeReport,null,2);el('summary').textContent=r.status==='review_only' ? r.rows.length+' records; '+items.length+' require review; '+r.rows.filter(x=>x.recount_agrees).length+' matching recount outcomes.' : 'Count independence needs review.';}
 }catch(e){if(epoch===version){el('output').textContent='Invalid or incomplete input';if(!el('input-error').textContent)el('input-error').textContent='Check CSV headers, row format and metadata JSON. No report was generated.';}}finally{if(epoch===version)el('run').disabled=false}};
