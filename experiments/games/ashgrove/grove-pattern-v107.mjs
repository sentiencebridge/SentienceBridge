// Decorative bounded phyllotaxis, not collision geometry or biological simulation.
export function grovePattern(count=55,mode='golden'){
 if(!Number.isInteger(count)||count<1||count>144||!['golden','radial'].includes(mode))return null;
 const turn=mode==='golden'?(3-Math.sqrt(5))/2:3/8;
 return Object.freeze(Array.from({length:count},(_,i)=>{const r=2.6*Math.sqrt((i+.5)/count),a=2*Math.PI*i*turn;return Object.freeze({x:5.8+r*Math.cos(a),z:5.8+r*Math.sin(a),color:i%3})}))
}
