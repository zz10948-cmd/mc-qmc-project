"""Sampling rules and integrands on the unit cube."""
import numpy as np
from scipy.stats import qmc
RANDOM_METHODS = ('MC', 'RHalton', 'RSobol')
DETERMINISTIC_METHODS = ('Halton', 'Sobol')
METHOD_IDS = {s:i+1 for i,s in enumerate(RANDOM_METHODS+DETERMINISTIC_METHODS)}
FUNCTIONS = ('decay', 'equal', 'step')

def first_primes(d):
    if not isinstance(d,(int,np.integer)) or d < 1:
        raise ValueError('d must be a positive integer')
    primes, candidate = [], 2
    while len(primes) < d:
        if all(candidate % p for p in primes if p*p <= candidate):
            primes.append(candidate)
        candidate += 1
    return primes

def radical_inverse(indices, base):
    if base < 2 or int(base) != base:
        raise ValueError('base must be an integer >= 2')
    raw = np.asarray(indices)
    if np.any(raw < 0) or np.any(raw != np.floor(raw)):
        raise ValueError('indices must be nonnegative integers')
    n = raw.astype(np.int64).copy()
    values = np.zeros(n.shape)
    place = 1.0/base
    while np.any(n):
        values += (n % base)*place
        n //= base
        place /= base
    return values

def halton(n,d,start=0):
    if int(n)!=n or n<1 or int(start)!=start or start<0:
        raise ValueError('n positive and start nonnegative integers required')
    indices = np.arange(start,start+n,dtype=np.int64)
    return np.column_stack([radical_inverse(indices,p) for p in first_primes(d)])

def seed_for(master,d,method,replicate):
    return int(np.random.SeedSequence([master,d,METHOD_IDS[method],replicate]).generate_state(1)[0])

def points(method,m,d,seed=0):
    if int(m)!=m or m<0:
        raise ValueError('m must be a nonnegative integer')
    n=2**int(m)
    if method=='MC':
        return np.random.default_rng(seed).random((n,d))
    if method=='Halton':
        return halton(n,d)
    if method=='RHalton':
        return qmc.Halton(d,scramble=True,rng=np.random.default_rng(seed)).random(n)
    if method in ('Sobol','RSobol'):
        return qmc.Sobol(d,scramble=(method=='RSobol'),bits=52,
                         rng=np.random.default_rng(seed)).random_base2(m)
    raise ValueError(method)

def weights(kind,d):
    if kind=='decay':
        return 1.0/np.arange(1,d+1,dtype=float)**2
    if kind=='equal':
        return np.full(d,1.0/np.sqrt(d))
    raise ValueError(kind)

def evaluate(kind,x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]==0:
        raise ValueError('x must be a nonempty two-dimensional point array')
    if kind in ('decay','equal'):
        return np.prod(1.0+(x-.5)*weights(kind,x.shape[1]),axis=1)
    if kind=='step':
        return (np.sum(x-.5,axis=1)>0).astype(float)
    if kind=='shift':
        if x.shape[1]!=2:
            raise ValueError('shift is defined only in dimension 2')
        return (x.sum(axis=1)>.8).astype(float)
    raise ValueError(kind)

def truth(kind):
    return {'decay':1.,'equal':1.,'step':.5,'shift':.68}[kind]

def variance(kind,d):
    if kind in ('step','shift'):
        p=truth(kind)
        return p*(1-p)
    return float(np.expm1(np.log1p(weights(kind,d)**2/12).sum()))

def effective_dimensions(kind,d,fraction=.99):
    z=weights(kind,d)**2/12
    total=variance(kind,d)
    trunc=np.expm1(np.cumsum(np.log1p(z)))/total
    coefficients=np.array([1.])
    for v in z:
        coefficients=np.convolve(coefficients,[1.,v])
    orders=np.cumsum(coefficients[1:])/total
    return int(np.searchsorted(trunc,fraction)+1),int(np.searchsorted(orders,fraction)+1)
