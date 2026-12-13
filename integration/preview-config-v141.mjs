// Explicit allowlisted origin and release, no privileged credentials or dynamic model filenames.
export function validatePreview(c,origin){
 if(!c||typeof c!=='object'||typeof c.anon!=='string'||c.anon.startsWith('sb_secret_')||!Array.isArray(c.manifest)||!Array.isArray(c.allowedOrigins)||!c.allowedOrigins.includes(origin))throw Error('preview configuration');
 const url=new URL(c.base),page=new URL(origin);if(c.anon.split('.').length===3){try{const p=JSON.parse(atob(c.anon.split('.')[1].replace(/-/g,'+').replace(/_/g,'/')));if(p.role!=='anon')throw Error('privileged key');}catch{throw Error('invalid public key');}}
 const local=['localhost','127.0.0.1'].includes(url.hostname)&&['localhost','127.0.0.1'].includes(page.hostname)&&url.protocol==='http:'&&page.protocol==='http:';
 const hosted=url.protocol==='https:'&&/^[a-z0-9]+\.supabase\.co$/.test(url.hostname)&&page.protocol==='https:'&&c.mode==='preview'&&typeof c.release==='string'&&/^v[0-9]+$/.test(c.release);
 if((!local&&!hosted)||url.username||url.password||url.pathname!=='/'||url.search||url.hash)throw Error('origin denied');
 if(c.manifest.length>24||new Set(c.manifest.map(r=>r.name)).size!==c.manifest.length||c.manifest.some(r=>!r||typeof r.name!=='string'||!/^[-a-z0-9.]+$/.test(r.name)))throw Error('manifest inventory');
 const names=['g1.onnx','g1.json','composition-parser.onnx','composition-decoder.onnx','composition-memory.onnx','composition-attention.onnx','composition.json'];for(const n of names){const rows=c.manifest.filter(r=>r.name===n);if(rows.length!==1||!Number.isSafeInteger(rows[0].bytes)||rows[0].bytes<1||rows[0].bytes>8000000||!/^[0-9a-f]{64}$/.test(rows[0].sha256))throw Error('manifest');}
 return c;
}