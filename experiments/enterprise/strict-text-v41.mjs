// Prevent lossy UTF-8 decoding and BOM normalization from making different source bytes equivalent.
export async function strictText(file){
 const bytes=new Uint8Array(await file.arrayBuffer());
 if(bytes.length>=3&&bytes[0]===239&&bytes[1]===187&&bytes[2]===191)throw Error('BOM unsupported');
 return new TextDecoder('utf-8',{fatal:true}).decode(bytes);
}
