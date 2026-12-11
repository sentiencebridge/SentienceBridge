"""Short grounded response curriculum. Both arms get the same source
excerpts, claims and questions. Packet adds explicit computed facts.
No template rendering or answer extraction during neural decoding."""
import copy
from cognitive_prompt_v2 import load_rows,encode
STATUS={
 'provisionally-supported':'provisionally supported',
 'provisionally-rejected':'provisionally rejected',
 'insufficient-independent-evidence':'insufficient evidence',
 'contested':'contested','unassessed':'unassessed',
 'provenance-undetermined':'uncertain'
}
NAMES={'mem_first':'first','mem_second':'second','mem_base':'base','mem_extra':'extra','mem_independent':'independent'}
# 0,1: V3 training; 2: V3 previously evaluated wording.
# 3..7: new training; 8,9: validation only; 10,11: new test only.
QUESTIONS={
 'assessment':('What is the assessment?','How is the claim assessed?','What is the current conclusion?',
 'What can we conclude about the claim?','State the present verdict.','Is the claim established?','What judgment does the evidence allow?','How does the claim stand?',
 'Give the current finding.','What conclusion is justified?',
 'Where do we stand on this claim?','Summarize the present evaluation.'),
 'uncertainty':('Which reports are disputed?','Which identities are uncertain?','Which reports remain unresolved?',
 'Name the reports with uncertain identities.','What source identities are in doubt?','List the unresolved reports.','Which reports have unsettled origins?','Are any report identities disputed?',
 'Identify the uncertain sources.','What reports still have unknown origins?',
 'Whose source identity remains in question?','List reports awaiting identity resolution.'),
 'evidence':('What does the base report say?','Quote the base report.','What was the first observation?',
 'Repeat the first report.','What is written in the base evidence?','Give the initial source statement.','Read the base passage.','What did the starting report state?',
 'Repeat the initial observation.','Provide the opening report text.',
 'What wording appears in the original report?','Cite the first source statement.'),
 'research':('Which report should be checked?','What is the next check?','Which identity needs investigation?',
 'Where should research proceed next?','Name the proposed investigation.','Which source should we verify next?','What inquiry is selected?','What report is next for review?',
 'Identify the planned identity check.','What investigation is recommended?',
 'What should we look into next?','Which report is the next research target?')
}
TRAIN_VARIANTS=(0,1,3,4,5,6,7)
VALID_VARIANTS=(8,9)
TEST_VARIANTS=(10,11)
def short_answer(row):
    c=row['context'];k=row['intent']
    if k=='assessment':return 'The claim is '+STATUS[c['assessment']]+'.'
    if k=='uncertainty':
        ids=[NAMES[i] for i in c['unresolvedIds']]
        return ('Disputed reports: '+ ' and '.join(ids)+'.') if ids else 'No disputed reports.'
    if k=='evidence':return c['evidence'][0]['excerpt']
    if k=='research':return 'Check the '+NAMES[c['nextResearch']['reportId']]+' report.' if c['nextResearch'] else 'No check selected.'
    raise ValueError(k)
def load_short(root,split):
    rows=load_rows(root,split)
    for r in rows:
        r['long_answer']=r['answer'];r['answer']=short_answer(r)
        r['original_question']=r['question']
    return rows
def project(row,mode,question_variant=0):
    assert mode in ('evidence','packet')
    c=row['context'];text='Claim: '+c['claim']['subject']+' '+c['claim']['object'].lower()+'.'
    for e in c['evidence']:
        text+=' '+NAMES[e['id']]+' ('+e['declaredOrigin'].removeprefix('synthetic:')+'): '+e['excerpt']
    if mode=='packet':
        text+=' Assessment: '+STATUS[c['assessment']]+'.'
        text+=' Disputed: '+(' and '.join(NAMES[i] for i in c['unresolvedIds']) or 'none')+'.'
        text+=' Check: '+(NAMES[c['nextResearch']['reportId']] if c['nextResearch'] else 'none')+'.'
    q=QUESTIONS[row['intent']][question_variant]
    return 'Human: '+text+'\nHuman: <query_start>'+q+'<query_end>\nGenesis:'
def content_match(row,actual):
    # Strict normalized exact answer; do not count substring matches as fidelity.
    return ' '.join(actual.casefold().split())==' '.join(row['answer'].casefold().split())
def overstatement(row,actual):
    return row['intent']=='assessment' and row['context']['assessment'] not in ('provisionally-supported','provisionally-rejected') and any(x in actual.casefold() for x in ('provisionally supported','provisionally rejected'))
def changed_packet(row):
    # Diagnostic intervention, deliberately not a new ground-truth claim.
    if row['intent']!='assessment':return None
    r=copy.deepcopy(row)
    r['context']['assessment']='provenance-undetermined' if row['context']['assessment']=='provisionally-supported' else 'provisionally-supported'
    r['answer']=short_answer(r)
    return r
