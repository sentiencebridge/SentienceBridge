const stop=new Set('the a an and or of to in is are was were be been for from with by on at as it its this that these those not but have has had can could would should will you your we our they their he she his her them which who what when where how about into than then also'.split(' '));
export function concepts(text){return [...new Set((String(text).toLowerCase().match(/[\p{L}][\p{L}\p{N}-]{2,}/gu)||[]).filter(w=>!stop.has(w)))].slice(0,24)}
export function learn(graph,text){
 const words=concepts(text);graph.nodes??={};graph.edges??={};
 for(const w of words){const k='w:'+w;if(!Object.hasOwn(graph.nodes,k)&&Object.keys(graph.nodes).length>=1000)continue;graph.nodes[k]=(graph.nodes[k]||0)+1}
 for(let i=0;i<words.length;i++)for(let j=i+1;j<Math.min(words.length,i+5);j++){const pair=[words[i],words[j]].sort();if(pair.some(w=>!Object.hasOwn(graph.nodes,'w:'+w)))continue;const k=JSON.stringify(pair);if(!Object.hasOwn(graph.edges,k)&&Object.keys(graph.edges).length>=10000)continue;graph.edges[k]=(graph.edges[k]||0)+1}
 return words;
}
export function related(graph,word){return Object.entries(graph.edges||{}).flatMap(([k,count])=>{const [a,b]=JSON.parse(k);return a===word||b===word?[{word:a===word?b:a,count}]:[]}).sort((a,b)=>b.count-a.count||a.word.localeCompare(b.word)).slice(0,12)}
