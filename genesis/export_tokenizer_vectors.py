"""Create exact Python tokenizer fixtures independently of ONNX export."""
import json,sys
from pathlib import Path
from tokenizers import Tokenizer
from local_chat import format_request
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))));tok.save(str(out/'tokenizer.json'))
    inputs=['','hello world',' Hello  world! ','\n\tHuman: text','Café naïve — déjà vu','你好世界','🙂🚀','a a a a','<query_start>What is my name?<query_end>','<end>','name\u0301','123.45 and $5','Hello\r\nthere',format_request('My name is Tavi Nolu.','What is my name?'),format_request('I enjoy reading ancient maps.','What do I enjoy doing?'),format_request('','What is the meaning of life?')]
    rows=[]
    for text in inputs:
        ids=tok.encode(text).ids
        rows.append(dict(text=text,ids=ids,decoded=tok.decode(ids),with_special=tok.decode(ids,skip_special_tokens=False)))
    (out/'tokenizer_vectors.json').write_text(json.dumps(rows,ensure_ascii=False))
    print(json.dumps(dict(protocol='tokenizer-fixtures-v1',vectors=len(rows),model=json.loads(tok.to_str())['model']['type'])),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
