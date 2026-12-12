import {strictJSON} from './strict-save-json-v27.mjs';
import {restore as base,serialize as encode,MAX} from './save-v11.mjs';
export {MAX};
export function restore(raw){if(typeof raw!=='string'||raw.length>40000)throw Error('Invalid save');const d=strictJSON(raw);if(!d||Object.keys(d).length!==5||!['version','seed','log','explore','keys'].every(k=>Object.hasOwn(d,k)))throw Error('Invalid save schema');return base(raw);}
export function serialize(...args){const s=encode(...args);restore(s);return s;}
