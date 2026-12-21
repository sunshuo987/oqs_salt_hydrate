"""Reduced polyad variational check of additional intramolecular modes."""
from collections import Counter
from itertools import product
from math import factorial, prod
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh


def states(n, budget):
    if n==0:
        yield ()
    else:
        for i in range(budget+1):
            for rest in states(n-1,budget-i):
                yield (i,*rest)

def diagonalize(h,c,q,budget,targets,wavefunctions=False):
    n=len(h)
    basis=np.array(list(states(n,budget)),dtype=np.int64)
    radix=(budget+1)**np.arange(n-1,-1,-1,dtype=np.int64)
    keys=basis@radix
    assert np.all(np.diff(keys)>0)
    ham=diags(basis@h+h.sum()/2,format='csr')
    a=np.diag(np.sqrt(np.arange(1,budget+4)),1)
    coord=(a+a.T)/np.sqrt(2.)
    powers={i:np.linalg.matrix_power(coord,i) for i in (1,2,3,4)}
    canonical={}
    from itertools import combinations_with_replacement
    for idx in combinations_with_replacement(range(n),3):
        canonical[idx]=c[idx]/prod(factorial(v) for v in Counter(idx).values())
    canonical.update({idx:k/prod(factorial(v) for v in Counter(idx).values()) for idx,k in q.items()})
    for idx,coefficient in canonical.items():
        if abs(coefficient)<1e-12: continue
        counts=Counter(idx)
        active=list(counts)
        rs=[];cs=[];vs=[]
        for delta in product(*[range(-counts[i],counts[i]+1,2) for i in active]):
            target=basis[:,active]+np.asarray(delta)
            good=(target.min(axis=1)>=0)&(basis.sum(axis=1)+sum(delta)<=budget)
            if not np.any(good): continue
            src=np.flatnonzero(good)
            newkey=keys[src]+sum(radix[i]*x for i,x in zip(active,delta))
            dst=np.searchsorted(keys,newkey)
            assert np.all(keys[dst]==newkey)
            value=np.full(len(src),coefficient)
            for i,x in zip(active,delta):
                value*=powers[counts[i]][basis[src,i]+x,basis[src,i]]
            rs.append(dst);cs.append(src);vs.append(value)
        ham+=coo_matrix((np.concatenate(vs),(np.concatenate(rs),np.concatenate(cs))),shape=ham.shape).tocsr()
    # enough low states to identify the O-H fundamental and nearby bend overtones
    e,v=eigsh(ham,k=min(24,ham.shape[0]-2),which='SA',tol=1e-10)
    order=np.argsort(e);e=e[order];v=v[:,order]
    indices=np.searchsorted(keys,np.array(targets)@radix)
    w=abs(v[indices,1:])**2
    matches=np.argmax(w,axis=1)+1
    result={'basis_states':len(basis),'energies_cm':(e[matches]-e[0]).tolist(),'overlaps':w.max(axis=1).tolist(),'ground_energy_cm':float(e[0])}
    if wavefunctions:
        result['basis']=basis;result['vectors']=v;result['levels']=e-e[0];result['matches']=matches
    return result
