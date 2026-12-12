// Selectable alternate controls; no capture inside native form elements.
const maps=Object.freeze({arrows:Object.freeze({ArrowUp:'up',ArrowDown:'down',ArrowLeft:'left',ArrowRight:'right'}),wasd:Object.freeze({w:'up',s:'down',a:'left',d:'right'}),both:Object.freeze({ArrowUp:'up',ArrowDown:'down',ArrowLeft:'left',ArrowRight:'right',w:'up',s:'down',a:'left',d:'right'})});
export function direction(key,mode='both'){if(typeof key!=='string'||!Object.hasOwn(maps,mode))return null;const m=maps[mode],k=key.length===1?key.toLowerCase():key;return Object.hasOwn(m,k)?m[k]:null;}
