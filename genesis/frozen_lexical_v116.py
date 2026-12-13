"""V116: frozen lexical recombination and classifier/decoder error audit.
Diagnostic only: no training, no new authority, no checkpoint mutation.
"""
import hashlib, json, pathlib, sys, torch
from collections import Counter
from multitask_language_v115b import Model, VOC, I, FORMS, SLOTS, rows, encode, features, answer, generate

NEW = {
    'compare': ['compare {a} and {b}', 'how does {a} contrast with {b}', 'tell me how {a} compares against {b}'],
    'status': ['what is {a} status', 'give me the status for {a}', 'report {a} status'],
    'research': ['what evidence should i check for {a}', 'tell me which evidence to check for {a}', 'what evidence is needed to verify {a}'],
}
PAIRS = [(-91, 67), (31, 30), (30, 31), (0, 0), (61, -92), (-5, -5)]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    training_forms = {f.format(a=SLOTS[a], b=SLOTS[1-a]) for fs in FORMS.values() for f in fs for a in range(2)}
    cases = []
    for intent, forms in NEW.items():
        for form in forms:
            for a in range(2):
                b = 1-a
                q = form.format(a=SLOTS[a], b=SLOTS[b])
                assert q not in training_forms and all(t in I for t in q.split()), q
                for x,y in PAIRS:
                    for i in range(3):
                        for j in range(3):
                            mask=(i,j)
                            cases.append((intent,a,q,features(x,y,mask),answer(intent,x,y,mask,a,b)))
    assert len(cases)==972
    for seed in (11501,11502,11503):
        p=pathlib.Path(root)/f'v115b-{seed}.pt'
        before=digest(p)
        ck=torch.load(p,map_location='cpu',weights_only=True)
        assert ck['seed']==seed and ck['vocab']==VOC
        m=Model()
        m.load_state_dict(ck['state_dict'])
        m.eval()
        retained=sum(generate(m,q,n)==y for q,n,y,_ in rows(True))
        assert retained==594, (seed,retained)
        counts={k:Counter() for k in FORMS}
        confusion=Counter()
        samples=[]
        with torch.no_grad():
            for intent,a,q,n,y in cases:
                tokens=encode(q)
                i,o=m.classify(torch.tensor([tokens]))
                pred=list(FORMS)[int(i.argmax(-1).item())]
                order=int(o.argmax(-1).item())
                out=generate(m,tokens,n)
                c=counts[intent]
                c['total']+=1
                c['intent_correct']+=int(pred==intent)
                c['order_correct']+=int(order==a)
                c['exact']+=int(out==y)
                c['decoder_error_given_correct_intent_order']+=int(pred==intent and order==a and out!=y)
                confusion[f'{intent}->{pred}']+=1
                if out!=y and len(samples)<9:
                    samples.append(dict(question=q,expected=[VOC[k] for k in y],actual=[VOC[k] for k in out],intent=pred,order=order))
        assert before==digest(p)
        print(json.dumps(dict(protocol='genesis-v116-frozen-lexical-audit',seed=seed,retained=retained,retained_total=594,sha256=before,hash_unchanged=True,by_intent={k:dict(v) for k,v in counts.items()},confusion=dict(confusion),errors=samples,authority=False,caveat='Known vocabulary, unseen surface forms; diagnostic scores are not unrestricted language competence.')),flush=True)

if __name__=='__main__':
    main(sys.argv[1])
