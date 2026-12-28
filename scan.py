"""Fluorescence scans for the two schedules of the closed Gd triplet.

Run python3 -B scan.py beside periodic.py and checks.py.  The scan, eigenvalue
gaps and finite differences are numerical.  intervals.py checks force signs by
interval arithmetic. Units are Gamma = hbar = k_2 = 1. The input energies and
dipole conventions are those of periodic.py.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
from scipy.linalg import eig, eigvals, expm, solve, svdvals
from checks import D
from periodic import A, DECAY, J, N, Pe, commutator, k, n


def differences(v):
    return (v[:, None]-v[None, :]).ravel()


# Charges M-1 on the lower spaces and m on the upper space, for q = +1.
magnetic = np.concatenate([np.arange(-j,j+1) for j in (*J,3)])
charge = magnetic - (1-Pe.diagonal())
delta = differences(charge)
dipole = np.zeros((N,N))
dipole[21:,:21] = np.asarray(D(3,J,1,(1,1,1)),float)
interaction = commutator(dipole+dipole.T)
for matrix in (interaction,DECAY):
    row,col = matrix.nonzero()
    assert np.array_equal(delta[row],delta[col])
identity = np.eye(N).ravel()
reflection = np.concatenate([block[::-1] for block in np.split(np.arange(N),[5,12,21])])
permutation = (N*reflection[:,None]+reflection[None,:]).ravel()


def signs(ground):
    v = np.repeat((*ground,1),(*n,7))
    return np.outer(v,v).ravel()


class Sector:
    """Entries of one parity of the charge difference.

    Only the even sector carries trace and integrated fluorescence. Both
    sectors are needed for the relaxation rate of arbitrary initial states.
    """
    def __init__(self, odd=False):
        self.odd = odd
        self.ids = ids = np.flatnonzero(delta % 2 == int(odd))
        self.size = len(ids) + int(not odd)
        self.trace = identity[ids]
        self.rev = np.searchsorted(ids,permutation[ids])
        assert np.array_equal(ids[self.rev],permutation[ids])
        self.middle = signs((1,-1,1))[ids]
        self.last = signs((1,1,-1))[ids]
        self.blocks = []
        for diff in np.unique(delta[ids]):
            loc = np.flatnonzero(delta[ids] == diff)
            rows = ids[loc]
            B = DECAY[rows,:][:,rows].toarray().astype(complex)
            H = interaction[rows,:][:,rows].toarray()
            if diff == 0:
                loc = np.append(loc,len(ids))
                B = np.pad(B,((0,1),(0,1)))
                H = np.pad(H,((0,1),(0,1)))
                B[-1,:-1] = Pe.ravel()[rows]
            self.blocks.append((loc,B,H))
        if not odd:
            self.rev = np.append(self.rev,len(ids))
            self.middle = np.append(self.middle,1)
            self.last = np.append(self.last,1)

    def positive(self,d,tau,c):
        """One pure positive helicity, with all optical phases zero."""
        shift = -1j*differences(np.repeat((*d,0.),(*n,7)))[self.ids]
        if not self.odd:
            shift = np.append(shift,0.)
        P = np.zeros((self.size,self.size),complex)
        for loc,B,H in self.blocks:
            P[np.ix_(loc,loc)] = expm(tau*(B+c*H+np.diag(shift[loc])))
        return P

    def period(self,d,tau,count,c=1.):
        """Unchanged phases for two settings, (1,epsilon,q) for four."""
        assert count in (2,4)
        P = self.positive(d,tau,c)
        # Reflection adds the dipole signs (+,-,+). Undo them for two
        # settings. For four settings the negative helicity also flips J=4.
        h = self.middle if count==2 else self.middle*self.last
        minus = P[np.ix_(self.rev,self.rev)] * np.outer(h,h)
        pair = minus @ P
        if count==2:
            return pair
        # The second pair is the first with the J=3 sign reversed.
        return (pair * np.outer(self.middle,self.middle)) @ pair

    def fluorescence(self,U,period):
        """Solve only when the periodic state is unique."""
        assert not self.odd
        t = self.trace
        M = U[:-1,:-1]
        x = solve(np.eye(len(t))-M+np.outer(t,t),t)
        p = U[-1,:-1] @ x / period
        assert abs(t @ x - 1)<1e-10 and np.max(np.abs(M @ x-x))<1e-10
        rho = np.zeros(N*N,complex)
        rho[self.ids] = x
        rho = rho.reshape(N,N)
        assert np.max(np.abs(rho-rho.conj().T))<1e-9
        assert np.min(np.linalg.eigvalsh(rho))>-1e-10
        assert abs(p.imag)<1e-10 and 0<=p.real<=1
        return p.real


even,odd = Sector(), Sector(True)


def population(d,tau,count=4,c=1.):
    return even.fluorescence(even.period(d,tau,count,c),count*tau)


def benchmark(d,tau,count):
    U = even.period(d,tau,count)
    V = odd.period(d,tau,count)
    p = even.fluorescence(U,count*tau)
    values,left,right = eig(U[:-1,:-1],left=True,right=True)
    order = np.argsort(abs(values))
    a = np.abs(values[order])
    b = np.abs(eigvals(V))
    assert abs(a[-1]-1)<1e-9 and max(a[-2],max(b))<1
    radii = np.array([a[-2],max(b)])
    gaps = -np.log(radii)/(count*tau)
    print("Settings",count,"d",np.asarray(d),"tau",tau,"p",p)
    print("Even and odd moduli",*radii)
    print("Even and odd rates",*gaps,"photons per decay time",*(p/gaps))
    if count==4 and np.allclose(d,-k):
        # The slowest even mode contributes to the period-integrated count
        # starting with the maximally mixed ground state. Odd modes cannot.
        i = order[-2]
        row = left[:,i].conj()
        col = right[:,i]
        x = (identity-Pe.ravel())[even.ids]/21
        amplitude = (U[-1,:-1] @ col)*(row @ x)/((row @ col)*count*tau)
        print("Slow even eigenvalue and amplitude",values[i],amplitude)
        assert abs(amplitude)>1e-5
    return p


def check_slopes():
    for tau,slope in [(1.,0.02126745488144),(2.,-0.07091437426308)]:
        h = 1e-5
        a = population(-(1+h)*k,tau)
        b = population(-(1-h)*k,tau)
        approx = A*(a-b)/(2*h)
        print("Centered force slope",tau,approx)
        assert abs(approx-slope)<1e-8


def dark_examples():
    """Dimension of the fixed operator space, checked by singular values."""
    for d,dim in [((-1,-1,-1),49), ((-.7,-1,-1),4), ((-1,-.7,-1),1)]:
        total = 0
        for sector in (even,odd):
            U = sector.period(d,1.,2)
            M = U if sector.odd else U[:-1,:-1]
            sv = svdvals(np.eye(len(M))-M)
            assert not np.any((sv>1e-11) & (sv<1e-7))
            total += np.count_nonzero(sv<1e-11)
        print("Detunings",d,"fixed dimension",total)
        assert total==dim
    for u in (0.1,0.05,0.025,0.0125,0.00625):
        p = population(-u*k,1.,2)
        print("Two settings, u",u,"p",p,"p/u^2",p/u**2)


def grid_maxima():
    """Sampled maxima only. No interpolation or global assertion."""
    grid = np.arange(31)/5
    for c in (1.,.4):
        for tau in (.5,.7,1.,1.4,2.,3.):
            p = np.array([population(-u*k,tau,c=c) for u in grid])
            print("Strength",c,"duration",tau,"peak on 0.2 grid",
                  grid[p.argmax()],"height",p.max())


def curves():
    print("u p(tau=1) p(tau=2)")
    for i in range(71):
        u = i/20
        print(f"{u:.2f}",*(f"{population(-u*k,t):.10f}" for t in (1.,2.)))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    np.set_printoptions(precision=9)
    for d in [(-1.,-1.,-.7),(-1.,-1.3,-.7),-k]:
        for count in (2,4):
            benchmark(d,1.,count)
    benchmark(-k,2.,4)
    check_slopes()
    dark_examples()
    grid_maxima()
    curves()
