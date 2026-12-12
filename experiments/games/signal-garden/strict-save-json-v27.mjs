// Bounded JSON parser rejecting duplicate decoded object keys, including escaped equivalents.
export function strictJSON(raw){
 if(typeof raw!=='string'||raw.length>2000000)throw Error('JSON bound');
 let i=0,nodes=0;const ws=()=>{while(/[ \t\r\n]/.test(raw[i]??''))i++;};
 function str(){const start=i++;while(i<raw.length){const c=raw[i++];if(c==='\\'){i++;continue;}if(c==='"'){const v=JSON.parse(raw.slice(start,i));for(let j=0;j<v.length;j++){const n=v.charCodeAt(j);if(n>=0xD800&&n<=0xDBFF){const next=v.charCodeAt(++j);if(!(next>=0xDC00&&next<=0xDFFF))throw Error('unpaired surrogate');}else if(n>=0xDC00&&n<=0xDFFF)throw Error('unpaired surrogate');}return v;}}throw Error('unterminated string');}
 function val(depth){if(++nodes>50000)throw Error('JSON node bound');if(depth>64)throw Error('JSON depth');ws();const c=raw[i];
 if(c==='"'){str();return;}
 if(c==='{'||c==='['){i++;ws();const object=c==='{',end=object?'}':']',keys=new Set();if(raw[i]===end){i++;return;}while(true){ws();if(object){if(raw[i]!=='"')throw Error('key');const k=str();if(k.length>4096)throw Error('JSON key bound');if(keys.has(k))throw Error('duplicate key');keys.add(k);ws();if(raw[i++]!==':')throw Error('colon');}val(depth+1);ws();if(raw[i]===end){i++;return;}if(raw[i++]!==',')throw Error('separator');}}
 const re=/(?:true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)/y;re.lastIndex=i;const m=re.exec(raw);if(!m)throw Error('value');if(m[0].length>128)throw Error('numeric token bound');if(!['true','false','null'].includes(m[0])&&Number(m[0])===0&&/[1-9]/.test(m[0].split(/[eE]/)[0]))throw Error('numeric underflow');if(!['true','false','null'].includes(m[0])&&!Number.isFinite(Number(m[0])))throw Error('nonfinite number');if(!['true','false','null'].includes(m[0])&&Number.isInteger(Number(m[0]))&&!Number.isSafeInteger(Number(m[0])))throw Error('unsafe integer');i+=m[0].length;
 }
 val(0);ws();if(i!==raw.length)throw Error('trailing data');return JSON.parse(raw);
}
