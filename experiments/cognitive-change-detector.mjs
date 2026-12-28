// Sequential drift detector for observed prediction errors. Synthetic-only module.
export function emptyChangeDetector({windowSize=8,threshold=0.3,minSamples=6}={}){
 if(!Number.isInteger(windowSize)||windowSize<2||!Number.isInteger(minSamples)||minSamples<2||!Number.isFinite(threshold)||threshold<=0||threshold>1)throw new TypeError('Invalid detector settings');
 return {version:1,windowSize,threshold,minSamples,history:[],baseline:null,alerts:[]};
}
export function establishBaseline(state,errors){
 if(!state||state.version!==1||state.baseline!==null||!Array.isArray(errors)||errors.length<state.minSamples||errors.some(x=>typeof x!=='number'||x<0||x>1))throw new TypeError('Invalid baseline');
 return {...state,baseline:errors.reduce((s,x)=>s+x,0)/errors.length};
}
export function observeError(state,{id,error}){
 if(!state||state.version!==1||state.baseline===null||typeof id!=='string'||!id.trim()||typeof error!=='number'||!Number.isFinite(error)||error<0||error>1||state.history.some(x=>x.id===id))throw new TypeError('Invalid error observation');
 const history=[...state.history,{id,error}];
 const recent=history.slice(-state.windowSize);
 const recentError=recent.reduce((s,x)=>s+x.error,0)/recent.length;
 const drift=recent.length>=state.minSamples&&recentError-state.baseline>=state.threshold;
 const previousAlert=state.alerts.at(-1);
 const alerts=drift&&!previousAlert?.active?[...state.alerts,{id,active:true,recentError,baseline:state.baseline}]:!drift&&previousAlert?.active?[...state.alerts,{id,active:false,recentError,baseline:state.baseline}]:state.alerts;
 return {...state,history,alerts,status:drift?'possible-drift':'no-drift-detected',recentError};
}
export function cautiousConfidence(confidence,detector){
 if(typeof confidence!=='number'||!Number.isFinite(confidence)||confidence<0||confidence>1)throw new TypeError('Invalid confidence');
 return detector.status==='possible-drift'?0.5:confidence;
}
