"""Matched state persistence curriculum; synthetic data, CPU only.
Weston et al., https://arxiv.org/abs/1502.05698
"""
import json,random,sys,itertools
from pathlib import Path
import torch
import train_answerability_balance as base
from local_chat import load,generate
from train_matched_wording_v46 import scene
from train_position_pilot import replay
from audit_position_transfer import reasoning
from audit_object_v57 import cases
class LowRank(torch.nn.Module):
    def __init__(self,w,rank=4):
        super().__init__()
        self.a=torch.nn.Parameter(torch.randn(rank,w.shape[1])*0.02)
        self.b=torch.nn.Parameter(torch.zeros(w.shape[0],rank))
    def forward(self,w):return w+self.b@self.a
def row(ss,obj,owner):
    return dict(prompt='Human: '+' '.join(ss)+' <query_start>Who owns the '+obj+' now?<query_end>\nGenesis:',expected=owner+'.')
def sample(rng,intervention):
    a,b,c,d,e=rng.sample(['Nari','Kulo','Tero','Bami','Semu','Riko','Malo','Deni'],5)
    obj,other=rng.sample(['cup','hat','kite','lamp','bag','chair'],2)
    target=f'{a} owns a {obj}.'
    common=[f'{d} owns a {other}.',f'{d} gives the {other} to {c}.',f'{c} gives the {other} to {e}.']
    unchanged=row([target,*common],obj,a)
    # Control sees equal label frequency, with a transfer to the same answer.
    control=row([f'{b} owns a {obj}.',f'{b} gives the {obj} to {a}.',common[0]],obj,a)
    transferred=row([target,f'{a} gives the {obj} to {b}.',*common[:2]],obj,b)
    # Keep labels, objects, and relative event order identical. Vary only
    # placement of the target fact among unrelated events.
    order=rng.randrange(4)
    if intervention:order=3
    varied=row([*common[:order],target,*common[order:]],obj,a)
    # Same context, different question; control has the same answer and object
    # in a different single-target context. Preserve single-fact replay.
    paired=row([*common[:order],target,*common[order:]],other,c)
    control_pair=row(common,other,e)
    return [varied,transferred,control_pair,row([target],obj,a)]
def main(root,out):
    root,out=map(Path,(root,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ckpath=next(root.rglob('persistence.pt'));tokpath=next(root.rglob('tokenizer.json'));ck=torch.load(ckpath,map_location='cpu',weights_only=True)
    suites={}
    for r in cases():
        obj=r['q'].split()[3]
        suites.setdefault(r['kind'],[]).append(dict(prompt='Human: '+' '.join(r['sentences'])+' <query_start>'+r['q']+'<query_end>\nGenesis:',expected=r['expected']))
    suites['single_fact']=[row([f'{a} owns a {o}.'],o,a) for a in ['Karo','Tavi','Feno','Nolu'] for o in ['book','ball']]
    suites['retention']=list(reasoning())
    # Fresh recombinations: names and objects exchanged across earlier pools,
    # two unrelated events around the target, including reversed distractor order.
    suites['fresh_persistence']=[]
    for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3):
        obj,other='chair','cup'
        suites['fresh_persistence'].append(row([f'{b} owns a {other}.',f'{a} owns a {obj}.',f'{b} gives the {other} to {c}.'],obj,a))
    rng_eval=random.Random(59171)
    held=[base.scene(rng_eval,False) for _ in range(24)]
    for k in ('complete','known','unknown'):suites['language_'+k]=[x[k] for x in held]
    
    suites['fresh_order_book']=[row([f'{b} owns a ball.',f'{b} gives the ball to {c}.',f'{a} owns a book.'],'book',a) for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3)]
    suites['paired_fresh']=[]
    for a,b,c in itertools.permutations(['Karo','Tavi','Feno','Nolu'],3):
        ss=[f'{b} owns a hat.',f'{a} owns a lamp.',f'{b} gives the hat to {c}.']
        suites['paired_fresh']+= [row(ss,'hat',c),row(ss,'lamp',a)]
    suites['new_interleaved']=[]
    for a,b,c,d in itertools.permutations(['Karo','Tavi','Feno','Nolu']):
        ss=[f'{a} owns a bag.',f'{b} owns a kite.',f'{a} gives the bag to {c}.',f'{b} gives the kite to {d}.']
        suites['new_interleaved']+=[row(ss,'bag',c),row(ss,'kite',d)]
    suites['new_dual_persistence']=[]
    for a,b,c,d in itertools.permutations(['Karo','Tavi','Feno','Nolu']):
        ss=[f'{a} owns a kite.',f'{b} owns a chair.',f'{b} gives the chair to {c}.',f'{c} gives the chair to {d}.']
        suites['new_dual_persistence']+=[row(ss,'kite',a),row(ss,'chair',d)]
    suites['new_target_last']=[]
    for a,b,c,d in itertools.permutations(['Karo','Tavi','Feno','Nolu']):
        ss=[f'{b} owns a lamp.',f'{b} gives the lamp to {c}.',f'{c} gives the lamp to {d}.',f'{a} owns a bag.']
        suites['new_target_last']+=[row(ss,'bag',a),row(ss,'lamp',d)]
    suites['new_three_event_distractor']=[]
    for a,b,c,d in itertools.permutations(['Karo','Tavi','Feno','Nolu']):
        ss=[f'{b} owns a cup.',f'{b} gives the cup to {c}.',f'{c} gives the cup to {d}.',f'{a} owns a hat.']
        suites['new_three_event_distractor']+=[row(ss,'hat',a),row(ss,'cup',d)]
    for arm in ('baseline','role_only','role_evidence'):
        torch.manual_seed(5811);m,tok=load(ckpath,tokpath)
        if arm!='baseline':
            modules=[]
            if arm!='baseline':
                for p in m.parameters():p.requires_grad_(False)
                for name in (('role_query','role_key','evidence_q','evidence_k') if arm=='role_evidence' else ('role_query','role_key')):
                    layer=getattr(m,name);assert isinstance(layer,torch.nn.Linear)
                    torch.nn.utils.parametrize.register_parametrization(layer,'weight',LowRank(layer.weight))
                    modules.append(layer)
                    assert torch.equal(layer.weight,layer.parametrizations.weight.original)
            params=[p for p in m.parameters() if p.requires_grad]
            assert params
            print(json.dumps(dict(arm=arm,trainable=sum(p.numel() for p in params),total_params=sum(p.numel() for p in m.parameters()))),flush=True)
            rng=random.Random(5813);opt=torch.optim.AdamW([{'params':[p for n,p in m.named_parameters() if p.requires_grad and n.endswith('.a')],'lr':1e-3},{'params':[p for n,p in m.named_parameters() if p.requires_grad and n.endswith('.b')],'lr':1e-3}])
            for _ in range(100):
                rs=sample(rng,True)+scene(rng,True)
                seed=rng.randrange(2**30)
                old=base.scene(random.Random(seed),True)
                extra=replay(seed,3)
                rs+=extra+[old[k] for k in ('complete','known','unknown')]
                x,y=base.pack(rs,tok,m.config.context);m.train();lp,_=m(x);mask=y.ne(-100)
                nll=-lp.gather(-1,y.masked_fill(~mask,0).unsqueeze(-1)).squeeze(-1);loss=((nll*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
                assert torch.isfinite(loss);opt.zero_grad();loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
            if arm!='baseline':
                for name,p in m.named_parameters():
                    if not p.requires_grad:assert torch.equal(p.detach(),ck['model'][name.replace('.parametrizations.weight.original','.weight')])
                torch.save({n:p.detach() for n,p in m.named_parameters() if p.requires_grad},out/(arm+'_adapter_only.pt'))
                for layer in modules:torch.nn.utils.parametrize.remove_parametrizations(layer,'weight',leave_parametrized=True)
            torch.save(dict(ck,model=m.state_dict(),experiment=arm),out/(arm+'.pt'))
        m.eval();tok.save(str(out/'tokenizer.json'))
        for k,rs in suites.items():
            records=[]
            for r in rs:
                cap=min(24,m.config.context-len(tok.encode(r['prompt']).ids));assert cap>0
                a=generate(m,tok,r['prompt'],max_tokens=cap)['answer'];records.append(dict(r,actual=a,correct=a.casefold()==r['expected'].casefold()))
            print(json.dumps(dict(arm=arm,suite=k,total=len(records),correct=sum(r['correct'] for r in records))),flush=True)
            (out/(arm+'_'+k+'.json')).write_text(json.dumps(records))
    print(json.dumps(dict(protocol='genesis-evidence-role-v70',caveat='Matched 100 steps, same four-event curriculum and learning rates, role-only versus joint evidence/role adapters; joint arm has twice the trainable parameters. New four-event recombinations; historical suites diagnostic. No promotion.')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
