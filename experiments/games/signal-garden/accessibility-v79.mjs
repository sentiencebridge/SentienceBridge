// Local, explicit player settings; no profiling. Timing mode is optional.
export function accessibilitySettings(input={}){
 if(!input||Object.getPrototypeOf(input)!==Object.prototype||Object.keys(input).some(k=>!['reducedMotion','highContrast','untimed','textScale'].includes(k)))throw Error('settings');
 const {reducedMotion=false,highContrast=false,untimed=false,textScale=1}=input;
 if([reducedMotion,highContrast,untimed].some(v=>typeof v!=='boolean')||![1,1.25,1.5,2].includes(textScale))throw Error('settings');
 return Object.freeze({reducedMotion,highContrast,untimed,textScale,telemetry:false});
}
export function challengeClock(seconds,settings){if(!Number.isFinite(seconds)||seconds<=0||seconds>3600)throw Error('seconds');return accessibilitySettings(settings).untimed?null:seconds;}
