// GS1 modulo-10 validation; not proof of allocation, authenticity or scan quality.
export function validGTIN(value){if(typeof value!=='string'||!/^\d+$/.test(value)||![8,12,13,14].includes(value.length))return false;let sum=0;for(let i=value.length-2,w=3;i>=0;i--,w=4-w)sum+=Number(value[i])*w;return (10-sum%10)%10===Number(value.at(-1));}
export function normalizeGTIN(value){if(!validGTIN(value))throw Error('GTIN check digit');return value.padStart(14,'0');}
