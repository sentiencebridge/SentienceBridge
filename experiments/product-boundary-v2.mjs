// Experimental server-side scope adapter. Only a trusted server supplies client identity.
const contracts=Object.freeze({ashgrove:{version:'omega-dialogue-v1',operation:'dialogue',personalities:['warm and practical','direct and vigilant','curious and thoughtful']},inventory:{version:'omega-classify-v1',operation:'classify'},signal_garden:{version:'omega-hint-v1',operation:'hint'}});
export function productInterfaceV2({infer}){
 if(typeof infer!=='function')throw Error('inference');
 return Object.freeze({async invoke(client,r){
 const c=Object.hasOwn(contracts,client)?contracts[client]:null;if(!c||!r||Object.getPrototypeOf(r)!==Object.prototype||Object.keys(r).sort().join(',')!==(c.personalities?'input,operation,personality,version':'input,operation,version')||r.version!==c.version||r.operation!==c.operation||typeof r.input!=='string'||!r.input.trim()||r.input.length>512||c.personalities&&!c.personalities.includes(r.personality))return null;
 const job=Object.freeze({scope:'product:'+client,version:c.version,operation:c.operation,input:r.input,...(c.personalities?{personality:r.personality}:{}),writeMemory:false,train:false});
 try{const v=await infer(job);return typeof v==='string'&&v.length<=2048?v:null;}catch{return null;}
 }});
}