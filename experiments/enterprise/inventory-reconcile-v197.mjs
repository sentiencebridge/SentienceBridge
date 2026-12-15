import {mount,summary,reconcile} from './inventory-reconcile-v183.mjs';
import {parseCsv} from './inventory-review-v176.mjs';

// Use original CSV values, never split a displayed list of joined locations.
export function recountAt(receipt,expected,counted,location){
 summary(receipt,expected,counted);
 if(typeof location!=='string'||!location.trim()||location.length>120)return null;
 const loc=location.trim(),key=x=>JSON.stringify([x.product,x.serial]);
 const keys=raw=>new Set(parseCsv(raw).filter(x=>x.location===loc).map(key));
 const before=keys(expected),after=keys(counted);
 const rows=reconcile(expected,counted).issues.filter(x=>before.has(key(x))||after.has(key(x)))
   .map(x=>Object.freeze({...x,expectedHere:before.has(key(x)),countedHere:after.has(key(x))}));
 return Object.freeze({location:loc,rows:Object.freeze(rows),authority:false,applied:false});
}

export function mountRecount(doc){
 mount(doc);
 const el=id=>doc.getElementById(id),entry=el('location'),list=el('recount-list');
 const a=el('expected'),b=el('counted'),status=el('recount-note'),go=el('find');
 let receipt=null;
 const clear=()=>{list.replaceChildren();status.textContent=''};
 const expire=()=>{receipt=null;go.disabled=true;clear()};
 entry.addEventListener('input',clear);
 for(const input of [a,b])input.addEventListener('input',expire);
 el('review').addEventListener('click',()=>{
  expire();if(el('download').disabled)return;
  try{receipt=reconcile(a.value,b.value);go.disabled=false}catch{expire()}
 });
 function find(){
  clear();
  try{
   const result=recountAt(receipt,a.value,b.value,entry.value);
   if(!result){status.textContent='Enter one exact location.';return}
   for(const row of result.rows){
    const item=doc.createElement('li');
    const side=row.expectedHere?(row.countedHere?'both lists':'expected here'):'counted here';
    item.textContent=[row.product,row.serial,side,row.issue].join(' · ');list.append(item);
   }
   status.textContent=result.rows.length+' flagged at '+result.location+'. Check against the full review below.';
  }catch{expire();status.textContent='Compare the records again.'}
 }
 go.onclick=find;entry.addEventListener('keydown',e=>{if(e.key==='Enter'&&!go.disabled){e.preventDefault();find()}});
}
