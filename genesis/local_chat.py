"""Local, bounded Genesis inference interface. No network, tools or production writes."""
import argparse,json,math
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from contextual_query_model import ContextualQueryGenesis

def load(checkpoint,tokenizer):
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    cls=ContextualQueryGenesis if 'context_query.weight' in ck['model'] else SpanGateGenesis
    model=cls(Config(**ck['config']))
    model.boundary_id=ck['boundary_id'];model.end_question_id=ck['end_question_id']
    model.load_state_dict(ck['model']);model.eval()
    tok=Tokenizer.from_file(str(tokenizer))
    assert tok.get_vocab_size()==model.config.vocab_size
    assert tok.token_to_id('<query_start>')==model.boundary_id and tok.token_to_id('<query_end>')==model.end_question_id
    return model,tok

def format_request(context,question):
    if not isinstance(context,str) or not isinstance(question,str) or not question.strip():raise ValueError('Question required')
    if any(x in context or x in question for x in ('<query_start>','<query_end>','<end>','\nHuman:','\nGenesis:')):raise ValueError('Reserved dialogue markers')
    return 'Human: '+context.strip()+'\nGenesis: Thanks for sharing.\nHuman: <query_start>'+question.strip()+'<query_end>\nGenesis:'

@torch.no_grad()
def generate(model,tok,prompt,max_tokens=24):
    if not 1<=max_tokens<=48:raise ValueError('Invalid token limit')
    ids=tok.encode(prompt).ids
    if not ids or len(ids)+max_tokens>model.config.context:raise ValueError('Input exceeds context budget')
    generated=[];logs=[];margins=[];stopped=False
    for _ in range(max_tokens):
        lp,_=model(torch.tensor([ids+generated],dtype=torch.long))
        values,indices=lp[0,-1].topk(2)
        nxt=int(indices[0]);generated.append(nxt)
        logs.append(float(values[0]));margins.append(float(values[0]-values[1]))
        decoded=tok.decode(generated)
        if any(x in decoded for x in ('<end>','\nHuman:','\nGenesis:')):
            stopped=True;break
    answer=tok.decode(generated).split('<end>',1)[0].split('\nHuman:',1)[0].split('\nGenesis:',1)[0].strip()
    return dict(answer=answer,mean_logp=sum(logs)/len(logs),min_logp=min(logs),min_margin=min(margins),tokens=len(generated),stopped=stopped)

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--tokenizer',required=True);p.add_argument('--context',default='');p.add_argument('--question',required=True);a=p.parse_args()
    torch.set_num_threads(2)
    model,tok=load(a.checkpoint,a.tokenizer)
    print(json.dumps(generate(model,tok,format_request(a.context,a.question)),ensure_ascii=False))
if __name__=='__main__':main()
