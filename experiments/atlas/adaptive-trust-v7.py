"""Synthetic audit-only source reliability; audit arrives after feedback."""
import torch
def fixtures(y,seed):
 g=torch.Generator().manual_seed(seed);n,T=y.shape
 source=torch.randint(3,(n,T),generator=g);available=torch.rand(n,T,generator=g)<.65
 rates=torch.tensor([.05,.25,.45]);rates2=torch.tensor([.45,.25,.05])
 noise=torch.where(torch.arange(T)[None,:]<T//2,rates[source],rates2[source])
 labels=torch.where(torch.rand(n,T,generator=g)<noise,1-y,y)
 audited=(torch.rand(n,T,generator=g)<.4)&available
 return source,available,labels,audited
def weights(source,available,labels,y,audited,delay=3,audit_lag=5):
 # Shared source reliability over synthetic streams; decay old evidence.
 n,T=y.shape;good=torch.ones(3)*2;bad=torch.ones(3)*2;ws=torch.zeros(n,T);trace=[]
 for t in range(T):
  k=t-audit_lag
  if k>=0:
   good*=.92;bad*=.92
   for s in range(3):
    mask=audited[:,k]&(source[:,k]==s);same=labels[:,k]==y[:,k]
    good[s]+=(mask&same).sum();bad[s]+=(mask&~same).sum()
  reliability=good/(good+bad);trace.append(reliability.tolist())
  j=t-delay
  if j>=0:ws[:,j]=available[:,j]*((reliability[source[:,j]]-.5)*2).clamp(.05,1)
 return ws,trace
