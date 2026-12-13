import sys,json,pathlib,torch
from semantic_intent_v117 import Semantic,decoder_hash,examples,FRESH,FRESH_PAIRS
from multitask_language_v115b import VOC,P,B,E,generate
from frozen_lexical_v116 import digest
def main(root,out):
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 p=pathlib.Path(out);p.mkdir(parents=True,exist_ok=True)
 src=next(pathlib.Path(root).rglob('v117-11501.pt'));before=digest(src);ck=torch.load(src,map_location='cpu',weights_only=True)
 m=Semantic();m.load_state_dict(ck['state_dict']);m.eval();assert decoder_hash(m)==ck['decoder_sha256']
 cases=list(examples(FRESH,FRESH_PAIRS))
 q,n,y=cases[0][2:];prefix=torch.full((1,12),P,dtype=torch.long);prefix[0,0]=B
 torch.onnx.export(m,(torch.tensor([q]),torch.tensor([n]),prefix),str(p/'semantic.onnx'),input_names=['question','features','prefix'],output_names=['logits'],opset_version=17,dynamo=False)
 # All 24 held-out wordings, all masks and numeric values from first pair, independently generated expected tokens.
 selected=cases[::6];data=[dict(q=q,n=n,expected=generate(m,q,n)) for _,_,q,n,_ in selected]
 assert len(data)==216 and all(row['expected'] for row in data) and before==digest(src)
 (p/'semantic.json').write_text(json.dumps(dict(vocab=VOC,pad=P,bos=B,eos=E,rows=data)))
if __name__=='__main__':main(*sys.argv[1:])
