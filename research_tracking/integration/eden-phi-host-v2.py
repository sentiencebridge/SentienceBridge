"""Experimental compositional sidecar, not a native Omega/Kronos core replacement."""
import sys,torch,subprocess,json,pathlib,hashlib
from torch.nn import functional as F
torch.set_num_threads(2)
host,solver,artifact=sys.argv[1:]
assert host in ('omega','kronos')
hostseed={'omega':230057,'kronos':230071}[host]
rows=json.loads(subprocess.check_output(['node',str(pathlib.Path(__file__).with_name('phi-bridge-v2.cjs')),str(pathlib.Path(solver).resolve()),str(hostseed)],text=True,timeout=120))
keys=torch.cartesian_prod(torch.arange(12),torch.arange(4));held=(keys.sum(1)%4==1)
test_keys=keys[held];assert len(test_keys)==12
math_results={mode:dict(supported=sum(r['supported'] for r in rows),correct=sum(r['supported'] and r[mode]==r['truth'] for r in rows),accepted=sum(r['supported'] and r[mode] is not None for r in rows),unsupported_rejected=sum(not r['supported'] and r[mode] is None for r in rows),unsupported_n=sum(not r['supported'] for r in rows)) for mode in ('legacy','expanded')}
for seed in (11503,11504,11505):
 p=next(pathlib.Path(artifact).rglob(f'semantic-{seed}-factorized.pt'));pin=hashlib.sha256(p.read_bytes()).hexdigest()
 ck=torch.load(p,weights_only=True)
 bp=next(pathlib.Path(artifact).rglob(f'semantic-{seed}-bilinear.pt'));bpin=hashlib.sha256(bp.read_bytes()).hexdigest();bc=torch.load(bp,weights_only=True)
 g=torch.Generator().manual_seed(seed+154000)
 s=torch.randn(12,3,generator=g)*1.5;rel=torch.randn(4,3,generator=g)*1.5
 a=s[keys[:,0]];b=rel[keys[:,1]];probs=(a+b+.6*a*b).softmax(1)
 train_ids=torch.where(~held)[0];indices=train_ids[torch.randint(len(train_ids),(4096,),generator=g)]
 labels=torch.multinomial(probs[indices],1,generator=g).flatten()
 # Global empirical training prior, not held labels.
 global_prior=(torch.bincount(labels,minlength=3)+1).float();global_prior/=global_prior.sum()
 # Use actual independent V154 checkpoint for the semantic lookup.
 predictions=(ck['subject.weight'][test_keys[:,0]]+ck['relation.weight'][test_keys[:,1]]).softmax(1)
 a=bc['subject.weight'][test_keys[:,0]];b=bc['relation.weight'][test_keys[:,1]];bilinear=(a+b+bc['scale']*a*b).softmax(1)
 ev=torch.Generator().manual_seed(hostseed+seed)
 result={k:dict(n=0,correct=0,brier_sum=0.) for k in ('global_prior','legacy_plus_eden','expanded_plus_eden','expanded_plus_bilinear')}
 for r in rows:
  if not r['supported']:continue
  true_index=r['truth']%12;key=test_keys[true_index]
  q=probs[int(key[0])*4+int(key[1])]
  y=torch.multinomial(q,64,replacement=True,generator=ev);truth=F.one_hot(y,3)
  # When PHI abstains, return global prior for probability scoring only; no accepted exact forecast.
  for name,estimate in [('global_prior',global_prior),('legacy_plus_eden',global_prior if r['legacy'] is None else predictions[r['legacy']%12]),('expanded_plus_eden',global_prior if r['expanded'] is None else predictions[r['expanded']%12]),('expanded_plus_bilinear',global_prior if r['expanded'] is None else bilinear[r['expanded']%12])]:
   o=result[name];o['n']+=len(y);o['correct']+=int((estimate.argmax()==y).sum());o['brier_sum']+=float((estimate-truth).square().sum())
 for o in result.values():o['brier']=o.pop('brier_sum')/o['n']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==pin and hashlib.sha256(bp.read_bytes()).hexdigest()==bpin
 print(json.dumps(dict(protocol='eden-phi-host-sidecar-v2',host=host,seed=seed,math=math_results,semantic=result,artifact_sha256=pin,bilinear_sha256=bpin,scope='synthetic pipeline: PHI predicts finite-field recurrence state, explicit modulo-12 mapping selects a held Eden subject-relation combination, Eden V152 predicts outcome distribution; fresh recurrence seeds and semantic draws from V152 latent environment, not cross-domain general intelligence; global training prior scores abstentions, math coverage separate; no production or authority')),flush=True)
