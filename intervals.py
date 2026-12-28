"""Enclose the periodic force slopes for two and four settings by complex ball arithmetic.

Run with Python 3, SymPy and python-flint. No numerical input files.
All integers in model inputs are exact. No approximate linear solves.
"""
from functools import lru_cache
from sympy.physics.wigner import clebsch_gordan
from flint import ctx, arb, acb, acb_mat

# Physical states (0 denotes the excited manifold), followed by an
# integrated fluorescence coordinate in the space of matrix entries.
states = [(J,M) for J in (2,3,4,0)
          for M in range(-(J or 3),(J or 3)+1)]
pairs = [(i,j) for i in states for j in states
         if (i[1] + (i[0]==0) - j[1] - (j[0]==0)) % 2 == 0]
n = len(pairs)
index = {pair:r for r,pair in enumerate(pairs)}
assert n == 394
gaps = {2:27135695,3:26920571,4:26602718,0:0}


def wave(J):
    return arb(gaps[J])/gaps[2]


@lru_cache(None)
def dipole(J,m,q):
    """Signed square root of the exact rational squared coefficient."""
    c = clebsch_gordan(3,1,J,m,q,m+q)
    if not c:
        return arb(0)
    a,b = (c*c).as_numer_denom()
    v = (arb(int(a))/int(b)).sqrt()
    return v if c>0 else -v


def couplings(state):
    """Off-diagonal entries in one column of H for q=epsilon=1."""
    J,M = state
    if J:
        if abs(M-1)<=3:
            yield (0,M-1),dipole(J,M-1,1)
    else:
        for j in (2,3,4):
            if abs(M+1)<=j:
                yield (j,M+1),dipole(j,M,1)


def generator(middle=None):
    # Build by columns on matrix units. Use detunings d_J - h k_J at
    # h = 0. For the four-setting case d_J = -k_J. For two settings
    # d = (-1,-middle/10,-7/10). The derivative is the same in both.
    if middle is None:
        d = {j:-wave(j) for j in gaps}
    else:
        d = {0:0,2:-1,3:-arb(middle)/10,4:-arb(7)/10}
    L = acb_mat(n+1,n+1)
    tangent = []
    ii = acb(0,1)
    for r,(a,b) in enumerate(pairs):
        J,M = a
        K,N = b
        h = ii*(wave(J)-wave(K))
        tangent.append(h)
        L[r,r] = ii*(d[K]-d[J]) - arb(int(J==0)+int(K==0))/2
        for i,z in couplings(a):
            L[index[i,b],r] = -ii*z
        for j,z in couplings(b):
            L[index[a,j],r] = ii*z
        if J==K==0:
            if M==N:
                L[n,r] = 1
            for j in (2,3,4):
                for p in (-1,0,1):
                    if max(abs(M+p),abs(N+p))<=j:
                        row = index[(j,M+p),(j,N+p)]
                        L[row,r] = (arb(7)/(3*(2*j+1)) *
                                    dipole(j,M,p)*dipole(j,N,p))
    return L,tangent+[acb(0)]


def exponential(middle=None):
    L,tangent = generator(middle)
    # Charge i is M-1 on the lower states and m on upper states.
    def charge(a):
        return a[1]-int(a[0]!=0)
    charge_diff = [charge(a)-charge(b) for a,b in pairs]+[0]
    P,Q = acb_mat(n+1,n+1),acb_mat(n+1,n+1)
    for i,k in enumerate(charge_diff):
        for j,l in enumerate(charge_diff):
            if k!=l:
                assert L[i,j]==0
    for k in sorted(set(charge_diff)):
        ids = [r for r,l in enumerate(charge_diff) if l==k]
        d = len(ids)
        U = acb_mat(2*d,2*d)
        for i,r in enumerate(ids):
            U[i,i+d] = tangent[r]
            for j,s in enumerate(ids):
                U[i,j] = U[i+d,j+d] = L[r,s]
        V = U.exp()
        for i,r in enumerate(ids):
            for j,s in enumerate(ids):
                P[r,s],Q[r,s] = V[i,j],V[i,j+d]
    return P,Q


def setting(P,Q,q,eps,last):
    # Reflection sends each Clebsch-Gordan coefficient to (-1)^J
    # times itself when q changes sign. Restore the prescribed phases.
    signs = {0:1,2:1,3:q*eps,4:last}
    ids = [index[(J,q*M),(K,q*N)] for (J,M),(K,N) in pairs]+[n]
    phases = [signs[J]*signs[K] for (J,M),(K,N) in pairs]+[1]
    def transform(A):
        return acb_mat(n+1,n+1,
            [A[r,s] if phases[i]==phases[j] else -A[r,s]
             for i,r in enumerate(ids) for j,s in enumerate(ids)])
    return transform(P),transform(Q)


def certify(P,Q,tau,left,right,count=4):
    # P = augmented one-setting propagation and Q = its h derivative.
    if count==4:
        mats = [setting(P,Q,q,e,q) for q,e in [(1,1),(-1,1),(1,-1),(-1,-1)]]
    else:
        assert count==2
        mats = [setting(P,Q,q,1,1) for q in (1,-1)]
    M = mats[0][0]
    for U,V in mats[1:]:
        M = U*M
    r = acb_mat(n+1,1,[int(i==j) for i,j in pairs]+[0])
    S = r*r.transpose() - M
    for i in range(n+1):
        S[i,i] += 1
    S[n,n] += 1
    z = S.solve(r,algorithm="precond")
    # Apply the derivative of the period product to z, with z held fixed.
    y,x = acb_mat(n+1,1),z
    for U,V in mats:
        y,x = V*x+U*y,U*x
    v = S.solve(y,algorithm="precond")
    assert (r.transpose()*z)[0,0].contains(1)
    assert (r.transpose()*v)[0,0].contains(0)
    A = sum(wave(j) for j in (2,3,4))/3
    p,dp = z[n,0]/(count*tau),v[n,0]/(count*tau)
    assert p.imag.contains(0) and dp.imag.contains(0)
    slope = A*dp.real
    print("Settings",count,"duration",tau,"p",p.real,"derivative",dp.real,"slope",slope,flush=True)
    assert slope>arb(left)/10**8 and slope<arb(right)/10**8


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    ctx.prec = 128
    P,Q = exponential()
    certify(P,Q,1,2126745,2126746)
    certify(P*P,Q*P+P*Q,2,-7091438,-7091437)
    for middle,lo,hi in [(10,1118008,1118009),(13,-564248,-564247)]:
        print("Middle detuning -%s/10" % middle,flush=True)
        P,Q = exponential(middle)
        certify(P,Q,1,lo,hi,count=2)
    print("All four signs verified.")

