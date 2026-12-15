// Read-only synthetic inventory discrepancy review. Source data is never modified or uploaded.
export function parseCsv(raw){
 if(typeof raw!=='string'||raw.length>200000)throw Error('CSV exceeds local size limit');
 raw=raw.replace(/^\uFEFF/,'');const rows=[];let row=[],field='',quoted=false,closed=false;
 const push=()=>{row.push(field);field='';closed=false};const finish=()=>{push();if(row.some(x=>x!==''))rows.push(row);row=[]};
 for(let i=0;i<raw.length;i++){const c=raw[i];if(quoted){if(c==='"'){if(raw[i+1]==='"'){field+='"';i++}else{quoted=false;closed=true}}else field+=c;continue}
 if(c===','){push();continue}if(c==='\n'||c==='\r'){if(c==='\r'&&raw[i+1]==='\n')i++;finish();continue}
 if(closed)throw Error('Unexpected character after closing quote');if(c==='"'){if(field)throw Error('Unexpected quote');quoted=true}else field+=c}
 if(quoted)throw Error('Unclosed quote');finish();
 if(rows.length<2||rows.length>1001||rows[0].join(',')!=='product,serial,location')throw Error('Use product,serial,location header and 1–1000 rows');
 return rows.slice(1).map((r,i)=>{if(r.length!==3||r.some(v=>!v.trim()||v.length>120||/[\r\n\x00-\x1f]/.test(v)))throw Error('Invalid row '+(i+2));return Object.freeze({row:i+2,product:r[0].trim(),serial:r[1].trim(),location:r[2].trim()})})
}
export function review(raw){const rows=parseCsv(raw),groups=new Map();for(const r of rows){const k=JSON.stringify([r.product,r.serial]);if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r)}
 const discrepancies=[];for(const group of groups.values())if(group.length>1){const conflict=new Set(group.map(r=>r.location)).size>1;for(const r of group)discrepancies.push({...r,issue:conflict?'location conflict':'duplicate record'})}
 return Object.freeze({source:raw,count:rows.length,discrepancies:Object.freeze(discrepancies.map(Object.freeze)),authority:false,applied:false})
}
function cell(v){let s=String(v);if(/^[=+\-@\s]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
export function exportReview(receipt,raw){if(!receipt||receipt.source!==raw||receipt.authority||receipt.applied)throw Error('Source changed; review again');return ['row,product,serial,location,issue',...receipt.discrepancies.map(r=>[r.row,r.product,r.serial,r.location,r.issue].map(cell).join(','))].join('\r\n')+'\r\n'}
export function mount(doc){const by=id=>doc.getElementById(id),input=by('source'),file=by('file'),status=by('status'),table=by('results'),download=by('download');let receipt=null,epoch=0;
 function invalidate(){receipt=null;table.replaceChildren();download.disabled=true;status.textContent='Source changed. Review again. No changes applied.'}
 input.addEventListener('input',()=>{epoch++;invalidate()});file.addEventListener('change',async()=>{const tick=++epoch;invalidate();try{const f=file.files[0];if(!f||f.size>200000)throw Error('File unavailable or too large');const raw=await f.text();if(tick!==epoch)return;input.value=raw;status.textContent='File loaded locally. Review to continue.'}catch(e){if(tick===epoch)status.textContent=e.message}})
 by('review').onclick=()=>{invalidate();try{receipt=review(input.value);for(const r of receipt.discrepancies){const tr=doc.createElement('tr');for(const k of ['row','product','serial','location','issue']){const td=doc.createElement('td');td.textContent=r[k];tr.append(td)}table.append(tr)}status.textContent=receipt.count+' source records; '+receipt.discrepancies.length+' flagged rows. No changes applied.';download.disabled=false}catch(e){status.textContent=e.message+'. No changes applied.'}};
 download.onclick=()=>{try{const text=exportReview(receipt,input.value),url=URL.createObjectURL(new Blob([text],{type:'text/csv'})),a=doc.createElement('a');a.href=url;a.download='inventory-discrepancies.csv';a.click();URL.revokeObjectURL(url)}catch{invalidate()}}}
