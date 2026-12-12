"""V46: matched replay, auxiliary question-conditioned relation-prefix and first-value-token loss. No inference labels."""
import random,json,sys,itertools,collections
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from memory_model_v24 import MemoryGenesis
from question_model_v30 import IsolatedQuestionGenesis
from role_model_v31 import RoleQuestionGenesis
from continuation_model_v40 import ContinuationGenesis
from span_gate_model_v41 import SpanGateGenesis
from context_question_v44 import ContextQuestionGenesis
from dialogue_v40 import ordered_span
from dialogue_v40 import scene as continuation_scene,episodes as continuation_episodes,continuation_terms,continuation_diagnostic
from evaluate_dialogue_greedy import answer
from dialogue_v33 import dialogue,dialogue_set
from dialogue_v34 import batch_dialogue,evaluation_set,evaluate_language
from dialogue_v35 import episode,episodes,episode_rows,evaluate_rollouts
from dialogue_v36 import episode as compositional_episode,episodes as compositional_episodes
from dialogue_v37 import scene as grounding_scene,episodes as grounding_episodes,rows_for_scene,span_indices,evaluate_grounding
from dialogue_v38 import aligned_targets,copy_terms,new_episodes,evaluate_copy
from dialogue_v39 import scene as diverse_scene,episodes as diverse_episodes,evaluate_complete

def boundary_terms(m,row,tok,formatter,i,y,gate):
    span=ordered_span(row,tok,formatter)
    if not span:return []
    first,src,token=span[0]
    last=span[-1][0]
    assert int(y[i,first])==token
    F=torch.nn.functional
    terms=[-torch.log(m.pointer_attention[i,first,src].clamp_min(1e-12))+F.softplus(-gate[i,first,0])]
    positive=[F.softplus(2.0-m.continuation_logit[i,p,0]) for p,_,_ in span[1:]]
    negative=[F.softplus(2.0+m.continuation_logit[i,p,0]) for p in (first,last+1) if p<y.shape[1] and int(y[i,p])!=-100]
    if positive:terms.append(torch.stack(positive).mean())
    if negative:terms.append(torch.stack(negative).mean())
    return terms

def contrast_rows(ep):
    # Same initial facts and acknowledgement, two independent questions.
    # No previous answer can leak the requested value.
    first,one,two=ep['turns']
    assert one[2] and two[2] and one[2]!=two[2]
    out=[]
    for q,other in [(one,two),(two,one)]:
        row=rows_for_scene(dict(kind=ep['kind'],turns=[first,q]))[1]
        row['negative_fact']=other[2];row['negative_value']=other[3];row['negative_answer']=other[1]
        out.append(row)
    return out

def contrast_positions(row,tok,formatter):
    enc,pos,evidence,value=span_indices(row,tok,formatter)
    alt=dict(row,ground_fact=row['negative_fact'],ground_value=row['negative_value'],
             ground_start=row['prompt'].index(row['negative_fact']))
    _,_,negative_evidence,negative_value=span_indices(alt,tok,formatter)
    assert not set(value)&set(negative_value)
    return pos,value,negative_value

@torch.no_grad()
def evaluate_pairs(m,tok,formatter,eps,tag,step,out,phase):
    m.eval();records=[]
    for i,ep in enumerate(eps):
        for r in contrast_rows(ep):
            p=formatter(r['prompt']);assert len(tok.encode(p).ids)+24<=m.config.context
            actual=answer(m,tok,p,max_tokens=24)
            m(torch.tensor([tok.encode(p).ids]))
            pos,value,negative=contrast_positions(r,tok,formatter)
            correct_mass=float(m.role_attention[0,pos,value].exp().sum())
            wrong_mass=float(m.role_attention[0,pos,negative].exp().sum())
            records.append(dict(scene=i,expected=r['expected'],actual=actual,
                exact=actual.casefold()==r['expected'].casefold(),correct_mass=correct_mass,wrong_mass=wrong_mass,
                wrong_value=r['negative_value'].casefold() in actual.casefold(),
                correct_value=r['ground_value'].casefold() in actual.casefold()))
    n=len(records);summary=dict(correct=sum(r['exact'] for r in records),total=n,
        pairs_correct=sum(records[i]['exact'] and records[i+1]['exact'] for i in range(0,n,2)),pairs=n//2,
        correct_value=sum(r['correct_value'] for r in records),wrong_value=sum(r['wrong_value'] for r in records),
        correct_mass=sum(r['correct_mass'] for r in records)/n,wrong_mass=sum(r['wrong_mass'] for r in records)/n)
    report=dict(model=tag,step=step,phase=phase,contrast_pairs=summary)
    if phase=='test':report['samples']=records[:8]
    (out/f'{tag}_contrast_{phase}_{step}.json').write_text(json.dumps(dict(report,records=records),indent=2))
    print(json.dumps(report),flush=True);return summary

def main(root,stories,out):
    root,stories,out=map(Path,(root,stories,out));out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(next(root.rglob('tokenizer.json'))))
    ck=torch.load(next(root.rglob('control_best.pt')),map_location='cpu',weights_only=True)
    cfg=Config(**ck['config'])
    start_id=ck['boundary_id'];end_id=ck['end_question_id']
    assert tok.token_to_id('<query_start>')==start_id and tok.token_to_id('<query_end>')==end_id
    assert tok.get_vocab_size()==cfg.vocab_size
    def format_prompt(p):
        # Last sentence is the question in this synthetic benchmark.
        body,suffix=p.rsplit('\nGenesis:',1)
        if '\nHuman: ' in body:
            split=body.rfind('\nHuman: ')+len('\nHuman: ')
        else:split=body.rfind('. ')+2
        if split<2:split=len('Human: ')
        return body[:split]+'<query_start>'+body[split:]+'<query_end>\nGenesis:'+suffix
    def formatted(r):
        return dict(r,prompt=format_prompt(r['prompt']))
    pool=[''.join(x).capitalize() for x in itertools.product('bdfgklmnprst','aeiou','lmnr','aeiou')]
    random.Random(2201).shuffle(pool)
    train=pool[:700];val=pool[700:760];test=pool[900:1000]
    assert len(test)==100 and not set(train)&set(val+test) and not set(val)&set(test)
    story_ids={k:torch.tensor(tok.encode((stories/(k+'.txt')).read_text()).ids,dtype=torch.long) for k in ('train','validation')}
    dialogues_val=evaluation_set(val,'val',3410,90);dialogues_test=evaluation_set(test,'test',3411,180)
    regression_dialogue=dialogue_set(test,'test',3311,120)
    rollout_val=episodes(val,'val',3515,15)
    rollout_test=episodes(test,'test',3516,40)
    composition_val=compositional_episodes(val,'val',3615,20)
    composition_test=compositional_episodes(test,'test',3616,40)
    grounding_val=grounding_episodes(val,'val',3715,20)
    grounding_test=grounding_episodes(test,'test',3716,50)
    copy_val=new_episodes(val,'val',3815,20)
    copy_test=new_episodes(test,'test',3816,50)
    diverse_val=diverse_episodes(val,'val',3915,20)
    diverse_test=diverse_episodes(test,'test',3916,50)
    cont_val=continuation_episodes(val,'val',4015,20)
    cont_test=continuation_episodes(test,'test',4016,50)
    fresh_test=continuation_episodes(test,'test',4116,50)
    extra_test=continuation_episodes(test,'test',4616,50)
    pairval_rng=random.Random(4315);pairtest_rng=random.Random(4416)
    contrast_val=[continuation_scene(pairval_rng,val,'val',i%3) for i in range(24)]
    contrast_test=[continuation_scene(pairtest_rng,test,'test',i%3) for i in range(60)]
    fresh_pair_rng=random.Random(4617)
    fresh_pairs=[]
    seen={r['prompt'] for e in contrast_test+contrast_val for r in contrast_rows(e)}
    for i in range(60):
        for attempt in range(1000):
            e=continuation_scene(fresh_pair_rng,test,'test',i%3)
            # The original hobby/food-only family has a tiny finite surface space.
            # Expand only the fresh test vocabulary with meaningful combinations.
            if i%3==2:
                act=next(t[3] for t in e['turns'][1:] if 'You enjoy ' in t[1])
                food=next(t[3] for t in e['turns'][1:] if 'Your favorite food is ' in t[1])
                activities=['collecting sea shells','drawing city maps','repairing bicycle gears','reading travel books','building wooden shelves','growing garden flowers','writing short songs','walking forest paths']
                foods=['baked sweet potatoes','warm vegetable stew','fresh cucumber salad','roasted green beans','spiced tomato rice','grilled lemon fish','soft banana bread','steamed winter squash']
                av=fresh_pair_rng.choice(activities);fv=fresh_pair_rng.choice(foods)
                def transform(x):
                    return x.replace(act,av).replace(food,fv) if x is not None else None
                e=dict(kind=e['kind'],turns=[tuple(transform(x) for x in t) for t in e['turns']])
            keys={r['prompt'] for r in contrast_rows(e)}
            if not keys & seen:
                fresh_pairs.append(e);seen.update(keys);break
        else:raise RuntimeError('Insufficient distinct contrast scenes')
    assert len(fresh_pairs)==60
    objects=['book','cup','hat','kite','lamp','bag','ball','chair']
    kinds=['chain','distractor','return','revision','unknown','identity','two_objects']
    def make(rng,names,kind,hops,variant):
        a,b,c,d,e,f,g,h=rng.sample(names,8);obj,other=rng.sample(objects,2)
        if kind=='identity':
            q=[f'My name is {a}. {b} is my friend. What is my name?',f'You can call me {a}. My friend is {b}. Which name did I give you?',f'I introduce myself as {a}. My friend is {b}. Who am I?',f'{b} is my friend, and I am called {a}. What should you call me?'][variant];expected=a
        elif kind=='revision':
            q=f'{a} says the {obj} belongs to {b}. Later {a} corrects this: the {obj} belongs to {c}. {d} has a {other}.';expected=c
        elif kind=='unknown':
            q=f'{a} owns a {obj}. {a} gives it to {b}. {c} owns a {other}. Who owns the missing notebook?';expected='I do not know'
        elif kind=='two_objects':
            base=f'{a} owns a {obj}. {b} owns a {other}. {a} gives the {obj} to {c}. {b} gives the {other} to {d}. {c} gives the {obj} to {e}.'
            target,expected=rng.choice([(obj,e),(other,d)])
            return dict(prompt='Human: '+base+f' Who owns the {target} now?\nGenesis:',expected=expected+'.',category=kind,base=base,alternate=other if target==obj else obj,alternate_answer=d if target==obj else e)
        else:
            chain=[a,b,c,d,e,g,h][:hops+1];q=f'{a} owns a {obj}.'
            for src,dst in zip(chain,chain[1:]):
                q+=' '+[f'{src} gives the {obj} to {dst}.',f'{src} hands the {obj} to {dst}.',f'{dst} receives the {obj} from {src}.',f'The {obj} passes from {src} to {dst}.'][variant]
                if kind=='distractor':q+=f' {f} has a {other}.'
            expected=chain[-1]
            if kind=='return':q+=f' {expected} returns the {obj} to {a}.';expected=a
        if kind not in ('unknown','identity'):q+=' '+[f'Who owns the {obj} now?',f'Who has the {obj}?',f'Who is the current owner of the {obj}?',f'Whose {obj} is it now?'][variant]
        return dict(prompt='Human: '+q+'\nGenesis:',expected=expected+'.',category=kind,hops=hops,variant=variant)
    def suites(names,seed,n):
        rng=random.Random(seed);result={}
        for label,hs,vs,ks in [('short',[1,2],[0,1],kinds[:6]),('length',[5,6],[0,1],kinds[:3]),('phrasing',[1,2],[3],['chain','distractor','return','identity']),('two_objects',[2],[0],['two_objects'])]:
            rows=[make(rng,names,k,rng.choice(hs),rng.choice(vs)) for k in ks for _ in range(n)]
            if label=='two_objects':
                rows=[z for i,r in enumerate(rows) for z in [dict(r,pair=i),dict(prompt='Human: '+r['base']+f" Who owns the {r['alternate']} now?\nGenesis:",expected=r['alternate_answer']+'.',category='two_objects',pair=i)]]
            result[label]=rows
        return result
    def paired(rng,names,count,events,variant):
        objs=rng.sample(objects,count)
        owners=dict(zip(objs,rng.sample(names,count)))
        latest={o:f'{owners[o]} owns a {o}.' for o in objs}
        statements=list(latest.values())
        rng.shuffle(statements)
        for _ in range(events):
            o=rng.choice(objs);src=owners[o]
            dst=rng.choice([n for n in names if n not in owners.values()])
            statements.append([f'{src} gives the {o} to {dst}.',f'{src} hands the {o} to {dst}.',f'{dst} receives the {o} from {src}.',f'The {o} passes from {src} to {dst}.'][variant])
            owners[o]=dst;latest[o]=statements[-1]
        base=' '.join(statements)
        return [dict(prompt='Human: '+base+f' Who owns the {o} now?\nGenesis:',expected=owners[o]+'.',category='binding',object_count=count,evidence=latest[o],query_object=objects.index(o)) for o in objs]
    def relational(rng,names,count,events,variant,domain):
        objs=rng.sample(objects,count)
        values=dict(zip(objs,rng.sample(names,count)))
        # Arbitrary names act as labels for locations or associated people.
        if domain=='location':
            initial=lambda o,v: f'The {o} is in {v}.'
            update=lambda o,a,b: [f'The {o} moves from {a} to {b}.',f'{b} is now the location of the {o}.',f'The {o} leaves {a} and arrives in {b}.',f'The {o} is relocated to {b} from {a}.'][variant]
            ask=lambda o: f'Where is the {o} now?'
        else:
            initial=lambda o,v: f'The {o} was made by {v}.'
            update=lambda o,a,b: [f'The record for the {o} is corrected: it was made by {b}.',f'{b}, not {a}, made the {o}.',f'The maker of the {o} is now recorded as {b}.',f'An updated record names {b} as maker of the {o}.'][variant]
            ask=lambda o: f'Who made the {o}?'
        latest={o:initial(o,values[o]) for o in objs}
        statements=list(latest.values());rng.shuffle(statements)
        for _ in range(events):
            o=rng.choice(objs);a=values[o];b=rng.choice([n for n in names if n not in values.values()])
            latest[o]=update(o,a,b);statements.append(latest[o]);values[o]=b
        base=' '.join(statements)
        return [dict(prompt='Human: '+base+' '+ask(o)+'\nGenesis:',expected=values[o]+'.',category=domain,object_count=count,evidence=latest[o],query_object=objects.index(o)) for o in objs]
    def relational_suite(names,seed,n,count,events,variant,domain):
        rng=random.Random(seed)
        return [dict(r,pair=i) for i in range(n) for r in relational(rng,names,count,events,variant,domain)]
    def binding_suite(names,seed,n,count,events,variant):
        rng=random.Random(seed)
        return [dict(r,pair=i) for i in range(n) for r in paired(rng,names,count,events,variant)]
    validation=suites(val,3401,10);final=suites(test,3402,30)
    # Independent questions; paired metrics require every answer in a scene.
    validation['binding_two']=binding_suite(val,3403,16,2,4,0)
    validation['binding_three']=binding_suite(val,3404,12,3,5,1)
    final['binding_two']=binding_suite(test,3405,40,2,5,1)
    final['binding_three']=binding_suite(test,3406,40,3,6,0)
    final['binding_rephrased']=binding_suite(test,3407,30,3,6,3)
    validation['binding_rephrased']=binding_suite(val,3413,12,3,6,3)
    final['binding_four']=binding_suite(test,3412,30,4,7,0)
    validation['binding_four']=binding_suite(val,3414,12,4,7,0)
    for d,seed in [('location',3420),('maker',3430)]:
        validation['binding_'+d]=relational_suite(val,seed,12,3,5,1,d)
        final['binding_'+d]=relational_suite(test,seed+1,30,3,6,2,d)
        final['binding_'+d+'_novel']=relational_suite(test,seed+2,30,3,6,3,d)
    # New scene seeds, previously evaluated entity pool.
    # Prior V24 held-out entities were inspected; these are new prompts, not virgin entities.
    assert not {r['prompt'] for rows in validation.values() for r in rows}&{r['prompt'] for rows in final.values() for r in rows}
    def encode(r):
        r=formatted(r)
        p=tok.encode(r['prompt']).ids;a=tok.encode(' '+r['expected']+'\n<end>').ids;f=p+a
        assert len(f)<=cfg.context+1 and tok.decode(f)==r['prompt']+' '+r['expected']+'\n<end>'
        return f[:-1],[-100]*(len(p)-1)+a
    def batch(rows):
        rows=[encode(r) for r in rows];L=max(len(x) for x,y in rows)
        return torch.tensor([x+[0]*(L-len(x)) for x,y in rows]),torch.tensor([y+[-100]*(L-len(y)) for x,y in rows])
    @torch.no_grad()
    def evaluate(m,tag,step,sets,phase):
        m.eval();report={}
        for label,rows in sets.items():
            results=[];vectors={};groups=collections.defaultdict(lambda:[0,0])
            for original in rows:
                r=formatted(original)
                got=answer(m,tok,r['prompt'],max_tokens=24);exact=got.casefold()==r['expected'].casefold()
                diag={}
                if 'evidence' in r:
                    enc=tok.encode(r['prompt']);m(torch.tensor([enc.ids]))
                    pos=len(enc.ids)-1;start=r['prompt'].rfind(r['evidence']);end=start+len(r['evidence'])
                    inds=[j for j,(a,b) in enumerate(enc.offsets) if a<end and b>start]
                    att=m.evidence_attention[0,pos].exp();ptr=m.pointer_attention[0,pos]
                    v=m.question_vector[0,pos].clone();prev=vectors.get(r['pair']);vectors[r['pair']]=v
                    diag=dict(query_class_correct=int(m.query_logits[0,pos].argmax())==r['query_object'],evidence_mass=float(att[inds].sum()),evidence_top_correct=int(att.argmax()) in inds,pointer_evidence_mass=float(ptr[inds].sum()),question_cosine=None if prev is None else float(torch.nn.functional.cosine_similarity(v,prev,dim=0)))
                    name=r['expected'][:-1];local=r['evidence'].rfind(name);assert local>=0
                    owner=[j for j,(a,b) in enumerate(enc.offsets) if a<start+local+len(name) and b>start+local]
                    diag['pointer_owner_mass']=float(ptr[owner].sum())
                    if isinstance(m,RoleQuestionGenesis):
                        role=m.role_attention[0,pos].exp()
                        diag['role_owner_mass']=float(role[owner].sum())
                        diag['role_top_correct']=int(role.argmax()) in owner
                results.append(dict(r,actual=got,exact=exact,diagnostics=diag));groups[r['category']][0]+=int(exact);groups[r['category']][1]+=1
            report[label]=dict(correct=sum(r['exact'] for r in results),total=len(results),categories=dict(groups),results=results)
            if label=='two_objects' or label.startswith('binding'):
                scenes=collections.defaultdict(list)
                for r in results:scenes[r['pair']].append(r['exact'])
                report[label]['all_correct_scenes']=sum(all(v) for v in scenes.values())
                report[label]['scene_total']=len(scenes)
        (out/f'{tag}_{phase}_{step}.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(model=tag,step=step,phase=phase,**{k:{a:b for a,b in v.items() if a!='results'} for k,v in report.items()})),flush=True)
        if phase=='test':
            for label in report:
                ds=[r['diagnostics'] for r in report[label]['results'] if r['diagnostics']]
                if ds:print(json.dumps(dict(model=tag,suite=label,diagnostics={k:sum(float(d[k]) for d in ds if d[k] is not None)/max(1,sum(d[k] is not None for d in ds)) for k in ds[0]})),flush=True)
            for label in report:print(json.dumps(dict(model=tag,step=step,suite=label,samples=report[label]['results'][:4])),flush=True)
        return sum(v.get('all_correct_scenes',v['correct'])/v.get('scene_total',v['total']) for v in report.values())/len(report)
    tok.save(str(out/'tokenizer.json'))
    # Verify offsets and training labels before optimization.
    for r in paired(random.Random(2888),train,3,5,0):
        assert r['evidence'] in r['prompt'] and r['expected'][:-1] in r['evidence']
    for tag in ['control','relation_prefix']:
        torch.manual_seed(3208)
        m=SpanGateGenesis(cfg)
        m.boundary_id=start_id;m.end_question_id=end_id
        m.load_state_dict(ck['model'])
        gate_capture={}
        def capture_gate(module,inputs,output):gate_capture['value']=output
        hook=m.copy_gate.register_forward_hook(capture_gate)
        if False:
            evaluate(m,'v42_control_baseline',0,final,'test')
            evaluate_language(m,tok,format_prompt,dialogues_test,story_ids['validation'],'v42_control_baseline',0,out,'test')
            evaluate_language(m,tok,format_prompt,regression_dialogue,story_ids['validation'],'v42_control_regression',0,out,'test')
            evaluate_rollouts(m,tok,format_prompt,rollout_test,'v42_control_baseline',0,out,'test')
            evaluate_rollouts(m,tok,format_prompt,composition_test,'v42_control_composition',0,out,'test')
            evaluate_grounding(m,tok,format_prompt,grounding_test,'v42_control_grounding',0,out,'test')
            evaluate_copy(m,tok,format_prompt,copy_test,'v42_control_copy',0,out,'test',gate_capture)
            evaluate_complete(m,tok,format_prompt,diverse_test,'v42_control_complete',0,out,'test')
            evaluate_complete(m,tok,format_prompt,cont_test,'v42_control_new_complete',0,out,'test')
            continuation_diagnostic(m,tok,format_prompt,cont_test,'v42_control_continuation',0,out,'test')
            evaluate_complete(m,tok,format_prompt,fresh_test,'v42_control_fresh_complete',0,out,'test')
            evaluate_complete(m,tok,format_prompt,extra_test,'v42_control_extra_complete',0,out,'test')
            evaluate_pairs(m,tok,format_prompt,contrast_test,'v42_control',0,out,'test')
        torch.manual_seed(3209)
        contrast_rng=random.Random(4348)
        opt=torch.optim.AdamW(m.parameters(),lr=2e-5);sampler=random.Random(3540);lang_rng=random.Random(3541);pair_rng=random.Random(3542);story_rng=random.Random(3543);episode_rng=random.Random(3544);composition_rng=random.Random(3645);ground_rng=random.Random(3746);diverse_rng=random.Random(3947);cont_rng=random.Random(4147);best=-1;best_step=0;generated_episode_count=0;aligned_count=0;unmatched_count=0;transition_count=0
        for step in range(1,501):
            count=sampler.choice([2,3,4])
            events=sampler.randint(3,6)
            variant=sampler.randrange(3)
            domain=sampler.choice(['location','maker'])
            # Consume identical random draws in both arms; curriculum is the intervention.
            owned=paired(sampler,train,count,events,variant)
            alt=relational(sampler,train,count,events,variant,domain)
            rows=paired(sampler,train,3,sampler.randint(3,6),sampler.randrange(4))
            rows+=alt
            rows += [make(sampler,train,sampler.choice(kinds[:6]),sampler.randint(1,6),sampler.randrange(4)) for _ in range(3)]
            original=[dialogue(lang_rng,train,'train') for _ in range(3)]
            paired_rows=batch_dialogue(pair_rng,train)
            ep=episode(episode_rng,train,'train')
            new_ep=compositional_episode(composition_rng,train,'train')
            if step%9!=0:ep=new_ep
            ground_ep=grounding_scene(ground_rng,train,'train')
            diverse_ep=diverse_scene(diverse_rng,train,'train')
            cont_ep=continuation_scene(cont_rng,train,'train')
            if step%3==1:
                rows+=original
            elif step%3==2:
                rows+=paired_rows
            elif step%12==3 or step%12==9:
                # Identical gold-history grounding rows in both arms. The
                # intervention is only the additional span supervision.
                # Alternate legacy and diverse rows, keeping three dialogue turns.
                rows+=rows_for_scene(cont_ep if step%12==9 else diverse_ep if step%24==3 else ground_ep)
            elif step%6==0:
                rows+=episode_rows(ep,m,tok,format_prompt,max_tokens=20)
                generated_episode_count+=1
            else:
                rows+=episode_rows(ep)
            if step%3==0:
                rows+=contrast_rows(continuation_scene(contrast_rng,train,'train',contrast_rng.randrange(3)))
            m.train();x,y=batch(rows);logp,loss=m(x,y)
            if True:
                terms=[]
                for i,r in enumerate(rows):
                    if 'evidence' not in r:continue
                    p=format_prompt(r['prompt']);enc=tok.encode(p)
                    start=p.rfind(r['evidence']);end=start+len(r['evidence'])
                    assert start>=0
                    positions=[j for j,(a,b) in enumerate(enc.offsets) if a<end and b>start]
                    assert positions and max(positions)<len(enc.ids)-1
                    # Probability mass assigned to supporting statement at first answer position.
                    terms.append(-torch.logsumexp(m.evidence_attention[i,len(enc.ids)-1,positions],dim=0))
                    terms.append(torch.nn.functional.cross_entropy(m.query_logits[i,len(enc.ids)-1].unsqueeze(0),torch.tensor([r['query_object']])))
                    if True:
                        name=r['expected'][:-1];local=r['evidence'].rfind(name);assert local>=0
                        owner=[j for j,(a,b) in enumerate(enc.offsets) if a<start+local+len(name) and b>start+local]
                        assert owner and set(owner)<=set(positions)
                        terms.append(-torch.logsumexp(m.role_attention[i,len(enc.ids)-1,owner],dim=0))
                auxiliary=torch.stack(terms).mean()
                loss=loss+auxiliary
                if step%250==0:print(json.dumps(dict(model=tag,step=step,evidence_loss=auxiliary.item())),flush=True)
            grounded_terms=[]
            for i,r in enumerate(rows):
                if 'ground_fact' not in r:continue
                enc,pos,evidence,value=span_indices(r,tok,format_prompt)
                assert pos<x.shape[1]
                grounded_terms.append(-torch.logsumexp(m.evidence_attention[i,pos,evidence],dim=0))
                grounded_terms.append(-torch.logsumexp(m.role_attention[i,pos,value],dim=0))
            if grounded_terms:
                grounded_loss=torch.stack(grounded_terms).mean()
                loss=loss+0.5*grounded_loss
                if step%75==0:print(json.dumps(dict(model=tag,step=step,grounding_loss=grounded_loss.item())),flush=True)
            direct_terms=[];boundary=[]
            for i,r in enumerate(rows):
                if 'ground_fact' not in r:continue
                aligned,miss=aligned_targets(r,tok,format_prompt)
                aligned_count+=len(aligned);unmatched_count+=miss
                terms,n=continuation_terms(m,r,tok,format_prompt,i,y)
                direct_terms.extend(terms);transition_count+=n
                boundary.extend(boundary_terms(m,r,tok,format_prompt,i,y,gate_capture['value']))
            if direct_terms:
                direct=torch.stack(direct_terms).mean()
                loss=loss+0.75*direct
                if step%75==0:print(json.dumps(dict(model=tag,step=step,direct_copy_loss=direct.item())),flush=True)
            if boundary:
                boundary_loss=torch.stack(boundary).mean()
                loss=loss+0.75*boundary_loss
                if step%75==0:print(json.dumps(dict(model=tag,step=step,boundary_loss=boundary_loss.item())),flush=True)
            if True:
                margins=[]
                for i,r in enumerate(rows):
                    if 'negative_fact' not in r:continue
                    pos,value,negative=contrast_positions(r,tok,format_prompt)
                    role=m.role_attention[i,pos]
                    positive=torch.logsumexp(role[value],dim=0)
                    wrong=torch.logsumexp(role[negative],dim=0)
                    margins.append(torch.nn.functional.softplus(2+wrong-positive))
                    aligned=ordered_span(r,tok,format_prompt)
                    if aligned:
                        p,src,token=aligned[0]
                        ptr=m.pointer_attention[i,p].clamp_min(1e-30).log()
                        margins.append(torch.nn.functional.softplus(2+torch.logsumexp(ptr[negative],dim=0)-ptr[src]))
                if margins:
                    contrast_loss=torch.stack(margins).mean()
                    loss=loss+.5*contrast_loss
                    if step%75==0:print(json.dumps(dict(model=tag,step=step,contrast_loss=float(contrast_loss.detach()))),flush=True)
            # Explicitly distinguish the relation phrase from the first copied
            # value token. Both are labels only during training.
            if tag=='relation_prefix':
                prefix_terms=[];entry_terms=[]
                for i,r in enumerate(rows):
                    if 'ground_fact' not in r:continue
                    span=ordered_span(r,tok,format_prompt)
                    if not span:continue
                    first,src,token=span[0]
                    assert int(y[i,first])==token
                    positions=torch.arange(first)
                    positions=positions[y[i,:first]!=-100]
                    if len(positions):
                        prefix_terms.append(-logp[i,positions,y[i,positions]].mean())
                    entry_terms.append(-logp[i,first,token])
                if prefix_terms:loss=loss+.5*torch.stack(prefix_terms).mean()
                if entry_terms:loss=loss+.5*torch.stack(entry_terms).mean()
                if step%75==0:print(json.dumps(dict(model=tag,step=step,prefix_rows=len(prefix_terms),entry_rows=len(entry_terms))),flush=True)
            # Rank the correct full answer above the counterfactual answer from the same facts.
            # Length-normalized token log likelihood, including the end marker. The positive
            # and negative share the identical question; only the candidate response differs.
            pair_indices=[i for i,r in enumerate(rows) if 'negative_answer' in r]
            if False and pair_indices:
                pos_scores=torch.stack([logp[i,y[i]!=-100].gather(1,y[i,y[i]!=-100].unsqueeze(1)).mean() for i in pair_indices])
                negatives=[dict(rows[i],expected=rows[i]['negative_answer']) for i in pair_indices]
                nx,ny=batch(negatives)
                if False:
                    with torch.random.fork_rng(devices=[]):
                        nlog,_=m(nx,ny)
                    neg_scores=torch.stack([nlog[j,ny[j]!=-100].gather(1,ny[j,ny[j]!=-100].unsqueeze(1)).mean() for j in range(len(negatives))])
                    ranking=torch.nn.functional.softplus(0.5+neg_scores-pos_scores).mean()
                    loss=loss+0.5*ranking
                    if step%75==0:print(json.dumps(dict(model=tag,step=step,sequence_rank_loss=float(ranking.detach()))),flush=True)
            if step%2==0:
                # A separate causal next-token pass without question markers.
                seq=story_ids['train'];starts=[story_rng.randrange(len(seq)-96) for _ in range(2)]
                sx=torch.stack([seq[i:i+96] for i in starts]);sy=torch.stack([seq[i+1:i+97] for i in starts])
                _,story_loss=m(sx,sy)
                loss=loss+0.5*story_loss
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);assert torch.isfinite(norm);opt.step()
            if step%250==0:
                reasoning_score=evaluate(m,tag,step,validation,'validation')
                lang=evaluate_language(m,tok,format_prompt,dialogues_val,story_ids['validation'],tag,step,out,'validation')
                rolls=evaluate_rollouts(m,tok,format_prompt,rollout_val,tag,step,out,'validation')
                live=rolls['generated_history']
                comp=evaluate_rollouts(m,tok,format_prompt,composition_val,tag+'_composition',step,out,'validation')['generated_history']
                g=evaluate_grounding(m,tok,format_prompt,grounding_val,tag+'_grounding',step,out,'validation')
                c=evaluate_copy(m,tok,format_prompt,copy_val,tag+'_copy',step,out,'validation',gate_capture)
                d=evaluate_complete(m,tok,format_prompt,diverse_val,tag+'_complete',step,out,'validation')
                n=evaluate_complete(m,tok,format_prompt,cont_val,tag+'_new_complete',step,out,'validation')
                score=0.45*reasoning_score+0.10*lang['dialogue_exact']/lang['dialogue_total']+0.10*live['followup_correct']/live['followup_total']+0.10*comp['followup_correct']/comp['followup_total']+0.10*g['followup_correct']/g['followup_total']+0.05*c['exact']/c['rows']+0.05*d['complete']/max(1,d['value_total'])+0.05*n['complete']/max(1,n['value_total'])
                pairscore=evaluate_pairs(m,tok,format_prompt,contrast_val,tag,step,out,'validation')
                score=.7*score+.3*pairscore['pairs_correct']/pairscore['pairs']
                checkpoint=dict(model=m.state_dict(),config=vars(cfg),steps=step,architecture='span_gate',intervention=tag,source_steps=ck.get('steps'),boundary_id=start_id,end_question_id=end_id)
                torch.save(checkpoint,out/f'{tag}_{step}.pt')
                if score>best:best=score;best_step=step;torch.save(checkpoint,out/f'{tag}_best.pt')
        chosen=torch.load(out/f'{tag}_best.pt',map_location='cpu',weights_only=True);m.load_state_dict(chosen['model'])
        print(json.dumps(dict(model=tag,selected_step=best_step,validation_macro_accuracy=best,generated_history_training_episodes=generated_episode_count,aligned_copy_tokens=aligned_count,unmatched_copy_tokens=unmatched_count,supervised_transitions=transition_count)),flush=True)
        evaluate(m,tag,best_step,final,'test')
        evaluate_language(m,tok,format_prompt,dialogues_test,story_ids['validation'],tag,best_step,out,'test')
        evaluate_language(m,tok,format_prompt,regression_dialogue,story_ids['validation'],tag+'_regression',best_step,out,'test')
        evaluate_rollouts(m,tok,format_prompt,rollout_test,tag,best_step,out,'test')
        evaluate_rollouts(m,tok,format_prompt,composition_test,tag+'_composition',best_step,out,'test')
        evaluate_grounding(m,tok,format_prompt,grounding_test,tag+'_grounding',best_step,out,'test')
        evaluate_copy(m,tok,format_prompt,copy_test,tag+'_copy',best_step,out,'test',gate_capture)
        evaluate_complete(m,tok,format_prompt,diverse_test,tag+'_complete',best_step,out,'test')
        evaluate_complete(m,tok,format_prompt,cont_test,tag+'_new_complete',best_step,out,'test')
        continuation_diagnostic(m,tok,format_prompt,cont_test,tag+'_continuation',best_step,out,'test')
        evaluate_complete(m,tok,format_prompt,fresh_test,tag+'_fresh_complete',best_step,out,'test')
        continuation_diagnostic(m,tok,format_prompt,fresh_test,tag+'_fresh_continuation',best_step,out,'test')
        evaluate_complete(m,tok,format_prompt,extra_test,tag+'_extra_complete',best_step,out,'test')
        continuation_diagnostic(m,tok,format_prompt,extra_test,tag+'_extra_continuation',best_step,out,'test')
        evaluate_pairs(m,tok,format_prompt,contrast_test,tag,best_step,out,'test')
        evaluate_pairs(m,tok,format_prompt,fresh_pairs,tag+'_fresh_pairs',best_step,out,'test')
        hook.remove()
if __name__=='__main__':main(*sys.argv[1:])
