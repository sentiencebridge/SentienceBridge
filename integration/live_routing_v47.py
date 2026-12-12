"""Live CPU inference from frozen V35. Intent rejection inspired by https://aclanthology.org/D19-1131/."""
import json,math,re,sys,random,copy
from collections import Counter
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import Config
from span_gate_model_v41 import SpanGateGenesis
from evaluate_dialogue_greedy import answer
from train_packet_handoff_v35 import project,QUESTIONS,MORE,short_answer
from cognitive_prompt_v3 import content_match
from packet_checked_response import checked_response as original_check
from cognitive_prompt_v3 import STATUS,NAMES
def checked_response(row,generated,allow_fallback=False):
    denied=dict(answer=None,mode='abstain',provenance=[])
    try:
      c=row['context'];e=c['evidence'];u=c['unresolvedIds'];n=c['nextResearch']
      if c.get('complete') is not True or row['intent'] not in ('assessment','uncertainty','evidence','research'):return denied
      if c['assessment'] not in STATUS or not isinstance(e,list) or not e or not isinstance(u,list):return denied
      ids=[x['id'] for x in e]
      if len(set(ids))!=len(ids) or any(i not in NAMES for i in ids):return denied
      if any(not isinstance(x['excerpt'],str) or not x['excerpt'].strip() for x in e):return denied
      if len(set(u))!=len(u) or any(i not in ids for i in u):return denied
      if n is not None and n['reportId'] not in ids:return denied
      if not isinstance(generated,str):return denied
      return original_check(row,generated,allow_fallback)
    except (KeyError,TypeError,ValueError,AttributeError):return denied
FORMS={k:list(QUESTIONS[k])+MORE[k][:5] for k in QUESTIONS}
FRESH={
 'assessment':['How well does the evidence establish the claim?','Give your judgment of the claim.','Is the claim supported or uncertain?'],
 'uncertainty':['Identify reports with unresolved source identities.','Which origins remain in dispute?','List reports whose provenance is uncertain.'],
 'evidence':['Quote the original report word for word.','Repeat the primary observation.','What exactly did the base report state?'],
 'research':['What source should we investigate next?','Which report needs another check?','Recommend the next verification step.']}
OOS=['What is the weather tomorrow?','Tell me a joke.','Translate this into French.','How do I bake bread?','What is your favorite color?','Find the nearest coffee shop.','What time is it?','Delete my account.','How do stars form?','What is two plus two?','Write a poem.','Book a flight.']
def words(q):return re.findall(r'[a-z]+',q.lower())
counts={k:Counter(w for q in qs for w in words(q)) for k,qs in FORMS.items()}
vocab=set().union(*(set(c) for c in counts.values()))
def route(q):
    ts=words(q);known=[t for t in ts if t in vocab]
    if len(known)<3 or len(known)/max(1,len(ts))<.5:return None
    scores=sorted([(sum(math.log((c[t]+1)/(sum(c.values())+len(vocab))) for t in known),k) for k,c in counts.items()],reverse=True)
    return scores[0][1] if scores[0][0]-scores[1][0]>=1.0 else None
# Complement the lexical classifier with a nearest-prototype agreement check.
def prototype(q):
    ts=set(words(q))
    if not ts:return None
    scores=sorted([(max(len(ts&set(words(x)))/len(ts|set(words(x))) for x in qs),k) for k,qs in FORMS.items()],reverse=True)
    return scores[0][1] if scores[0][0]>=.18 and scores[0][0]-scores[1][0]>=.04 else None
def guarded(q):
    a,b=route(q),prototype(q)
    return a if a and a==b else None
FRESH2={
'assessment':['Considering the reports, what finding is justified?','Give the conclusion, if one is supported.','What does the claim amount to on current evidence?'],
'uncertainty':['List identities for which the source is unresolved.','Which reports have uncertain provenance?','Where do source identity disagreements remain?'],
'evidence':['Give the exact words of the original observation.','Repeat the base report without changing its wording.','Quote the primary source excerpt.'],
'research':['Which source should receive the next verification check?','Recommend a follow-up provenance inquiry.','What investigation should follow these reports?']}
NEAR=['Assess my medical report.','Check the next flight report.','Quote my credit report.','Which identity do I use to sign in?','What evidence supports my tax return?','Write an original news report.','Tell me a song.','Find the nearest store.']
AMBIG=['Quote the evidence and give the verdict.','Give both the disputed identities and next check.','Tell me the conclusion and repeat the source.','List disputes and suggest research.']
def main(modelroot,tokroot,feedbackroot,negative_root,clarificationroot,out):
    # Prior benchmark annotations are host-supplied labels, not model self-certification.
    archive=json.loads(next(Path(feedbackroot).rglob('report.json')).read_text())
    old_questions=FRESH2.copy()
    baseline_guard=guarded
    global counts,vocab
    initial_counts={k:c.copy() for k,c in counts.items()}
    initial_vocab=set(vocab)
    labels={}
    for r in archive['records']:
      q=r['q'];label=r['intent']
      assert label in FORMS and (q not in labels or labels[q]==label)
      labels[q]=label
    assert len(labels)==12
    # Baseline predictions recorded BEFORE updating router statistics.
    new_questions={
      'assessment':['What is the warranted conclusion on this claim?','How should we assess the claim on these reports?','State the present supported judgment.'],
      'uncertainty':['Which report origins are uncertain?','List unresolved report provenance.','What sources have unsettled identity?'],
      'evidence':['Give the exact wording of the original report.','Repeat the foundational observation verbatim.','Quote the primary report text.'],
      'research':['What source should be verified next?','Name the next report to check.','Which provenance question needs further investigation?']}
    negatives=['Give the assessment of my medical records.','Quote my financial statement.','Check the next weather report.','State the assessment and quote the evidence.','List unresolved identities and suggest research.','Write a new report on cars.','What is my login password?','Find a source of cheap books.']
    probes=[q for qs in new_questions.values() for q in qs]+negatives
    assert not set(probes)&set(labels)
    base_predictions={q:baseline_guard(q) for q in probes}
    for q,k in labels.items():FORMS[k].append(q)
    counts={k:Counter(t for q in qs for t in words(q)) for k,qs in FORMS.items()}
    vocab=set().union(*(set(c) for c in counts.values()))

    # Compare similarity to independently labeled unsupported examples.
    negative_archive=json.loads(next(Path(negative_root).rglob('report.json')).read_text())
    neg_train=[r['q'] for r in negative_archive['oos']]
    assert not set(neg_train)&set(probes)
    def similarity(a,b):
        x,y=set(words(a)),set(words(b))
        return len(x&y)/max(1,len(x|y))
    def safe_guard(q):
        k=guarded(q)
        if not k:return None
        pos=max(similarity(q,s) for s in FORMS[k])
        neg=max(similarity(q,s) for s in neg_train)
        return k if pos>neg else None
    old_predictions={q:guarded(q) for q in probes}
    # Use only explicitly confirmed deferred templates from prior simulation.
    archive2=json.loads(next(Path(clarificationroot).rglob('report.json')).read_text())
    feedback={}
    for rr in archive2['records']:
      if rr['clarification_used'] and rr['clarification_correct']:
        q,k=rr['q'],rr['intent']
        assert k in FORMS and (q not in feedback or feedback[q]==k)
        feedback[q]=k
    assert feedback and not set(feedback)&set(probes)
    for q,k in feedback.items():FORMS[k].append(q)
    counts={k:Counter(t for q in qs for t in words(q)) for k,qs in FORMS.items()}
    vocab=set().union(*(set(c) for c in counts.values()))
    modelroot,tokroot,out=map(Path,(modelroot,tokroot,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    ck=torch.load(next(modelroot.rglob('diverse_handoff.pt')),map_location='cpu',weights_only=True)
    tok=Tokenizer.from_file(str(next(tokroot.rglob('tokenizer.json'))))
    m=SpanGateGenesis(Config(**ck['config']));m.boundary_id=ck['boundary_id'];m.end_question_id=ck['end_question_id'];m.load_state_dict(ck['model']);m.eval()
    rows=json.loads(next(modelroot.rglob('handoff.json')).read_text());rng=random.Random(171365);records=[]
    def gen(p):
        cap=min(32,m.config.context-len(tok.encode(p).ids));assert cap>0
        return answer(m,tok,p,max_tokens=cap)
    for intent,qs in new_questions.items():
      for r in rng.sample([r for r in rows if r['split']=='test32' and r['intent']==intent],8):
        r=dict(r,answer=short_answer(r));base=project(r,'packet',0)
        for q in qs:
          raw=gen(base.replace('<query_start>'+QUESTIONS[intent][0]+'<query_end>','<query_start>'+q+'<query_end>'))
          a,b=route(q),guarded(q);ans=None if a is None else gen(project(dict(r,intent=a),'packet',0))
          # The check sees the predicted intent, never the evaluation label.
          selected=dict(r,intent=b) if b else None
          final=None;mode='abstain'
          if selected:
            for candidate in (raw,ans):
              if candidate is None:continue
              check=checked_response(selected,candidate,allow_fallback=False)
              if check['mode']=='neural':final=check['answer'];mode='neural';break
          # Explicitly labeled structured fallback is allowed only after the
          # same guarded intent and packet check; never presented as neural output.
          fallback=checked_response(selected,raw,allow_fallback=True) if selected else None
          hybrid=final if final is not None else fallback['answer'] if fallback and fallback['mode']=='symbolic' else None
          # Validate provenance and preserve distinction between generated and structured answers.
          result=checked_response(selected,hybrid,allow_fallback=False) if selected and hybrid is not None else None
          known={x['id'] for x in r['context']['evidence']}|set(r['context']['unresolvedIds'])
          if r['context']['nextResearch']:known.add(r['context']['nextResearch']['reportId'])
          valid=result is not None and result['mode']=='neural' and all(i in known for i in result['provenance'])
          # No answer may survive a packet marked incomplete.
          blocked=checked_response(dict(selected,context=dict(selected['context'],complete=False)),hybrid,allow_fallback=True)['answer'] is None if selected and hybrid is not None else True
          assert blocked
          mutations=[]
          for change in ('duplicate','unknown','empty','bad_assessment','bad_research','bad_unresolved'):
            bad=copy.deepcopy(selected or dict(r,intent=intent));ctx=bad['context']
            if change=='duplicate':ctx['evidence'].append(copy.deepcopy(ctx['evidence'][0]))
            if change=='unknown':ctx['evidence'][0]['id']='foreign-id'
            if change=='empty':ctx['evidence'][0]['excerpt']=''
            if change=='bad_assessment':ctx['assessment']='invented'
            if change=='bad_research':ctx['nextResearch']={'reportId':'foreign-id'}
            if change=='bad_unresolved':ctx['unresolvedIds']=['foreign-id']
            mutations.append(checked_response(bad,raw,True)['answer'] is None)
          assert all(mutations)
          # Simulated clarification: explicit host test selection, not inferred intent.
          # Separately measure the upper bound when a user confirms the correct mode.
          confirmed=None
          if b is None:
            explicit=dict(r,intent=intent)
            candidate=gen(project(explicit,'packet',0))
            confirmed=checked_response(explicit,candidate,allow_fallback=True)
          records.append(dict(mutations_blocked=sum(mutations),clarification_used=confirmed is not None,clarification_correct=confirmed is not None and confirmed['answer'] is not None and content_match(r,confirmed['answer']),clarification_mode=confirmed['mode'] if confirmed else None,baseline_intent=base_predictions[q],provenance_valid=valid,provenance=result['provenance'] if valid else [],incomplete_blocked=blocked,hybrid=hybrid,hybrid_correct=hybrid is not None and b==intent and content_match(r,hybrid),fallback_used=hybrid is not None and final is None,final=final,final_correct=final is not None and b==intent and content_match(r,final),final_mode=mode,q=q,id=r['id'],intent=intent,raw=raw,routed=ans,raw_ok=content_match(r,raw),route_ok=ans is not None and content_match(r,ans),guard_ok=b is not None and ans is not None and content_match(r,ans),route_intent=a,guard_intent=b,agree=b is not None and ans is not None and raw.strip().casefold()==ans.strip().casefold()))
    oos=[dict(q=q,route=route(q),guard=guarded(q)) for q in negatives]
    report=dict(protocol='live-routing-v47-packet-validation',malformed_blocked=sum(r['mutations_blocked'] for r in records),new_feedback_templates=len(feedback),clarifications=sum(r['clarification_used'] for r in records),confirmed_correct=sum(r['clarification_correct'] for r in records),confirmed_neural=sum(r['clarification_correct'] and r['clarification_mode']=='neural' for r in records),old_guard_correct=sum(old_predictions[r['q']]==r['intent'] for r in records),old_oos_rejected=sum(old_predictions[q] is None for q in negatives),feedback_templates=len(labels),baseline_intent_correct=sum(r['baseline_intent']==r['intent'] for r in records),updated_intent_correct=sum(r['guard_intent']==r['intent'] for r in records),baseline_oos_rejected=sum(base_predictions[q] is None for q in negatives),provenance_valid=sum(r['provenance_valid'] for r in records),incomplete_blocked=sum(r['incomplete_blocked'] for r in records),hybrid_answered=sum(r['hybrid'] is not None for r in records),hybrid_correct=sum(r['hybrid_correct'] for r in records),fallback_used=sum(r['fallback_used'] for r in records),checked_answered=sum(r['final'] is not None for r in records),checked_correct=sum(r['final_correct'] for r in records),agreement_correct=sum(r['agree'] and r['raw_ok'] for r in records),agreement_answered=sum(r['agree'] for r in records),guarded_direct_correct=sum(r['guard_intent'] is not None and r['raw_ok'] for r in records),total=len(records),raw=sum(r['raw_ok'] for r in records),route=sum(r['route_ok'] for r in records),guard=sum(r['guard_ok'] for r in records),route_coverage=sum(r['route_intent'] is not None for r in records),guard_coverage=sum(r['guard_intent'] is not None for r in records),oos_total=len(oos),route_rejected=sum(r['route'] is None for r in oos),guard_rejected=sum(r['guard'] is None for r in oos),caveat='12 new in-scope templates on reused roots and 8 negative probes; negative examples taken from V42 archive, Prior deferred questions with simulated correct-intent confirmation added to router; not actual human feedback. Prior guarded router used as same-suite control. Explicit correct-intent selection is simulated only for deferred in-scope requests and scored separately; not autonomous accuracy or measured user behavior. Router updated from 12 distinct prior host-labeled templates; no neural weight update, no autonomous feedback or reciprocal learning claim. Packet consistency checked using predicted intent only; explicit symbolic fallback uses predicted intent, not ground truth label; no external fact verification or general moral claim. Provenance IDs checked against packet only; incomplete packet perturbation blocks fallback. Structural validation does not establish authenticity or external truth. No external execution.')
    print(json.dumps(report),flush=True);(out/'report.json').write_text(json.dumps(dict(report=report,records=records,oos=oos),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
