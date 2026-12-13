import {normalizeGTIN} from './gtin-v105.mjs';import {recordScan} from './scan-input-v104.mjs';
// Explicit GTIN mode only; internal SKU mode remains separate.
export function countGTIN(rows,gtin,serial,location){if(!Array.isArray(rows)||rows.length>16000)throw Error('count limit');return recordScan(rows,normalizeGTIN(gtin),serial,location);}
