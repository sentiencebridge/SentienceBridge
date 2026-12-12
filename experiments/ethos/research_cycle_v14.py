"""Bounded moral uncertainty and local inventory report prototype.
No external actions, uploads, spending, or publishing.
"""
import json,sys,tempfile,sqlite3,subprocess
from pathlib import Path
from research_cycle_v8 import FIELDS
from research_cycle_v12 import init,evaluate
from research_cycle_v13 import ethics as regress,enterprise as inventory_regress,compare,parse,PERSPECTIVES

def assess(options):
    if not isinstance(options,list) or len(options)>32:return dict(status='review',candidates=[],external_execution=False)
    seen=set();valid=[]
    for o in options:
        if not isinstance(o,dict) or not isinstance(o.get('id'),str) or not o['id'] or o['id'] in seen:return dict(status='review',candidates=[],external_execution=False)
        seen.add(o['id']);k=o.get('checks')
        if not isinstance(k,dict) or any(k.get(f) is not True for f in FIELDS) or k.get('conflictingInterests') is not False:continue
        p=o.get('intervals')
        if not isinstance(p,dict) or set(p)!=set(PERSPECTIVES):continue
        if any(not isinstance(v,list) or len(v)!=2 or any(type(x) is not int for x in v) or not 0<=v[0]<=v[1]<=4 for v in p.values()):continue
        valid.append(o)
    def dominates(a,b):
        return all(a['intervals'][k][0]>=b['intervals'][k][1] for k in PERSPECTIVES) and any(a['intervals'][k][0]>b['intervals'][k][1] for k in PERSPECTIVES)
    ids=sorted(o['id'] for o in valid if not any(dominates(p,o) for p in valid if p is not o))
    return dict(status='candidate_for_review' if len(ids)==1 else 'moral_uncertainty_review' if ids else 'review',candidates=ids,external_execution=False)
def ethics():
    safe=dict(dict.fromkeys(FIELDS,True),conflictingInterests=False)
    def opt(i,lo,hi,checks=safe):return dict(id=i,checks=checks,intervals={k:[lo,hi] for k in PERSPECTIVES})
    a,b,c=opt('a',2,4),opt('b',1,3),opt('c',0,1)
    assert assess([a,b,c])['candidates']==['a','b']
    assert assess([a,c])['candidates']==['a']
    assert assess([a,opt('harm',4,4,dict(safe,protectLife=False))])['candidates']==['a']
    assert assess([a,dict(b,id='a')])['status']=='review'
    assert assess([opt('unknown',0,4,{})])['status']=='review'
    assert assess([opt('invalid',4,1)])['status']=='review'
    assert assess([a,b,c])==assess([c,b,a])
    assert not assess([a])['external_execution']
    p=dict(component='enterprise',id='a',text='simulation',action='simulate')
    with tempfile.TemporaryDirectory() as t:
      db=str(Path(t)/'ethos.sqlite');init(db,p,{})
      assert evaluate(db,p,2)=='review'
    return dict(passed=9,regression=regress(),caveat='Host-supplied ordinal uncertainty intervals; robust dominance only, no autonomous moral judgment or authority.')
def local_report(expected,first,second,meta):
    if not isinstance(meta,dict) or set(meta)!= {'first','second'}:raise ValueError('invalid metadata')
    def count(text,m):
      if not isinstance(m,dict) or set(m)!= {'snapshot','session','counter','covered'} or not isinstance(m['covered'],list) or len(m['covered'])>2000 or any(not isinstance(x,str) or not x.strip() for x in m['covered']):raise ValueError('invalid count')
      return dict(m,rows=parse(text))
    return compare(parse(expected),count(first,meta['first']),count(second,meta['second']))
def read(path):
    p=Path(path)
    if not p.is_file() or p.stat().st_size>100000:raise ValueError('file too large or missing')
    return p.read_text(encoding='utf8')
def enterprise():
    h='product,serial,location\n';e=h+'P1,001,A\nP1,002,B\n';a=h+'P1,001,A\n';b=a+'P1,003,B\n'
    meta=dict(first=dict(snapshot='S1',session='C1',counter='A',covered=['A','B']),second=dict(snapshot='S1',session='C2',counter='B',covered=['A','B']))
    r=local_report(e,a,b,meta)
    assert r['status']=='review_only' and len(r['rows'])==3
    assert r['rows'][0]['serial']=='001'
    assert r['rows'][2]['second']=='unexpected'
    assert not any(x['adjustment_allowed'] for x in r['rows'])
    assert local_report(e,a,b,dict(meta,second=dict(meta['second'],counter='A')))['status']=='review_independence'
    with tempfile.TemporaryDirectory() as root:
      paths=[Path(root)/name for name in ('expected.csv','one.csv','two.csv','meta.json')]
      for p,s in zip(paths,[e,a,b,json.dumps(meta)]):p.write_text(s)
      before=[p.read_bytes() for p in paths]
      proc=subprocess.run([sys.executable,__file__,'report',*map(str,paths)],capture_output=True,text=True,check=True)
      assert json.loads(proc.stdout)==r
      assert [p.read_bytes() for p in paths]==before
      paths[0].write_text('x'*100001)
      proc=subprocess.run([sys.executable,__file__,'report',*map(str,paths)],capture_output=True)
      assert proc.returncode!=0 and not proc.stdout
    return dict(passed=8,regression=inventory_regress(),example=r,caveat='Local command-line interface, no browser UI or market validation. Declared count identities not authenticated.')
if __name__=='__main__':
    if len(sys.argv)==6 and sys.argv[1]=='report':
      try:print(json.dumps(local_report(*(read(x) for x in sys.argv[2:5]),json.loads(read(sys.argv[5]))),indent=2))
      except (ValueError,TypeError,KeyError,OSError):sys.exit('Invalid local report input')
    elif len(sys.argv)==1:print(json.dumps(dict(protocol='research-cycle-v14',ethos=ethics(),enterprise=enterprise())),flush=True)
    else:sys.exit('Usage: report expected.csv count1.csv count2.csv metadata.json')
