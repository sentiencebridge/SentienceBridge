// Browser camera adapter: explicit start, manual fallback, late stream disposal, no upload.
export function cameraScanner({mediaDevices,Detector,onCode,formats=['ean_13','ean_8','upc_a','code_128']}={}){
 if(typeof onCode!=='function')throw Error('callback');
 let epoch=0,stream=null,detector=null,busy=false;const stopTracks=s=>s?.getTracks?.().forEach(t=>t.stop());
 function stop(){epoch++;stopTracks(stream);stream=null;detector=null;}
 return Object.freeze({stop,async start(){stop();const token=epoch;if(typeof mediaDevices?.getUserMedia!=='function'||typeof Detector!=='function')return {mode:'manual'};
 try{const supported=typeof Detector.getSupportedFormats==='function'?await Detector.getSupportedFormats():formats;const usable=formats.filter(f=>supported.includes(f));if(!usable.length||epoch!==token)return {mode:'manual'};
 const d=new Detector({formats:usable});const s=await mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});if(epoch!==token){stopTracks(s);return {mode:'manual'};}stream=s;detector=d;return {mode:'camera',stream:s};
 }catch{if(epoch===token)stop();return {mode:'manual'};}},
 async scan(frame){if(!detector||busy)return false;const token=epoch,d=detector;busy=true;try{const hits=await d.detect(frame);if(token!==epoch||!Array.isArray(hits))return false;const codes=[...new Set(hits.map(h=>h?.rawValue).filter(v=>typeof v==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/.test(v)))];if(codes.length!==1)return false;onCode(codes[0]);return true;}catch{return false;}finally{busy=false;}}
 });
}