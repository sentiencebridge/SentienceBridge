// Static, inspectable architectural description. No introspection of private source or secrets.
export const ARCHITECTURE_VERSION=1;
export const ARCHITECTURE={
 version:ARCHITECTURE_VERSION,
 components:[
  {id:'research',name:'Research worker',role:'Selects frontier topics and fetches Wikipedia extracts',inputs:['frontier','searched'],outputs:['memory','searched']},
  {id:'memory',name:'Persistent memory',role:'Stores retrieved text and sources in the state snapshot',inputs:['research'],outputs:['recall','learning']},
  {id:'recall',name:'Memory retrieval',role:'Ranks keyword-matching memories; not semantic comprehension',inputs:['memory','topic'],outputs:['reflection','reasoning']},
  {id:'learning',name:'Associative and neural learning',role:'Updates concept graph and small word embeddings',inputs:['memory'],outputs:['graph','neural']},
  {id:'language',name:'Native language model',role:'Learns token transition counts; not a conversational LLM',inputs:['memory'],outputs:['language-state']},
  {id:'reflection',name:'Metacognition and curiosity',role:'Flags missing evidence and proposes bounded questions',inputs:['recall','frontier'],outputs:['frontier','reasoning']},
  {id:'reasoning',name:'Reasoning journal',role:'Records tentative hypotheses and source references',inputs:['recall','reflection'],outputs:['reasoningJournal']},
  {id:'advisor',name:'Self-improvement advisor',role:'Makes measurement-based recommendations only',inputs:['reasoningJournal','learning','recall'],outputs:['improvementJournal']},
  {id:'self-model',name:'Architecture self-model',role:'Exposes documented components and dependencies for inspection',inputs:['architecture'],outputs:['architectureReport']}
 ],
 edges:[['research','memory'],['memory','recall'],['memory','learning'],['memory','language'],['recall','reflection'],['recall','reasoning'],['reflection','reasoning'],['reasoning','advisor'],['learning','advisor'],['recall','advisor'],['self-model','advisor']]
};
export function inspectArchitecture(state){
 const components=ARCHITECTURE.components.map(c=>({...c,inputs:[...c.inputs],outputs:[...c.outputs]}));
 const edges=ARCHITECTURE.edges.map(e=>[...e]);
 const ids=new Set(components.map(c=>c.id));
 const invalidEdges=edges.filter(([a,b])=>!ids.has(a)||!ids.has(b));
 return {version:ARCHITECTURE_VERSION,cycle:Number(state?.cycle)||0,components,edges,valid:invalidEdges.length===0,invalidEdges,note:'A documented software architecture, not visual perception, self-awareness, or automatic code modification.'};
}
