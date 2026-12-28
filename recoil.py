"""Exact photon and recoil checks in the two spin models.

Python 3 and SymPy. All inputs are internal. The incident spectrum is
the symmetric, weak incoherent rate model of the paper. We ignore the
hyperfine frequency corrections in recoil and in spontaneous weights.
"""
from functools import lru_cache
from sympy import Matrix, Rational as R, eye, zeros, sqrt, simplify, ones
from sympy.physics.wigner import clebsch_gordan as cg, wigner_6j
from checks import magnetic, D

def pulses(j):
    js = (j-1,j,j+1)
    A, B = (D(j,js,q,(1,1,1)) for q in (1,-1))
    W = (D(j,js,1,(1,-1,1))+D(j,js,-1,(1,-1,1)))/sqrt(2)
    d, N = A.shape
    assert W*W.T == eye(d)
    dark = N-Matrix.vstack(A,B,W).rank()
    Z = D(j,js,0,(1,1,1))
    assert Z.T*Z == (eye(N)-B.T*B)*(eye(N)-A.T*A)
    H = (W*Z.T).applyfunc(simplify)
    S = eye(d)-H.T*H
    assert d-H.rank() == dark
    print("j =", j, "limiting no-photon probability", R(dark,N))
    for n in (1,5,50,100):
        value = (S**(2*n-1)).trace()/N
        print(n, "periods", float(value))
    return dark

@lru_cache(None)
def emission(I, ratios):
    """Rows are excited states. Columns are ground states."""
    b = {J:R(w,sum(ratios)) for J,w in zip((2,3,4),ratios)}
    upper = [(H,m) for H in (3+x for x in magnetic(I)) for m in magnetic(H)]
    lower = [(J,F,M) for J in b for F in (J+x for x in magnetic(I)) for M in magnetic(F)]
    E = zeros(len(upper),len(lower))
    for i,(H,m) in enumerate(upper):
        for a,(J,F,M) in enumerate(lower):
            q = M-m
            if abs(q)>1 or abs(F-H)>1: continue
            c = cg(H,1,F,m,q,M)
            E[i,a] = 7*b[J]*(2*H+1)*wigner_6j(J,F,I,H,3,1)**2*c*c
        for J in b:
            assert sum(E[i,a] for a,g in enumerate(lower) if g[0]==J)==b[J]
    return upper,lower,E

def recoil(I,ratios=(71,68,45),profile=None):
    if profile is None: profile=lambda J,F,H: 1
    upper,lower,E = emission(I,ratios)
    n,r = E.shape
    A = zeros(r,n)
    k = {2:27135695,3:26920571,4:26602718}
    B = zeros(n,1)
    C = zeros(n,1)
    for a,(J,F,M) in enumerate(lower):
        for i,(H,m) in enumerate(upper):
            transverse = abs(M-m)==1
            if transverse: A[a,i] = E[i,a]*profile(J,F,H)
            B[i] += E[i,a]*k[J]**2
            C[i] += E[i,a]*k[J]**2*R(2 if transverse else 1,5)
        total = sum(A[a,:])
        assert total>0
        A[a,:] = A[a,:]/total
    assert len(set(B))==1
    Q = E*A
    assert Q*ones(n,1)==ones(n,1)
    # Strict positivity of this power witnesses irreducibility.
    T=Q.applyfunc(lambda x:int(x!=0))
    assert min(T**n)>0
    W = Q.T-eye(n)
    W[-1,:] = ones(1,n)
    pi = W.inv()[:,n-1].T
    assert min(pi)>0 and sum(pi)==1 and pi*Q==pi
    eta = (pi*C)[0]/B[0]
    assert R(1,5) < eta < R(2,5)
    print("I =",I, "branches",ratios, "shape",E.shape,"eta",float(eta))
    return eta

def crossing_check():
    """Certify the single reversal of the two dark probabilities."""
    from sympy import Poly, symbols
    x = symbols("x")
    short = []
    for j in (3,R(7,2)):
        js = (j-1,j,j+1)
        Z = D(j,js,0,(1,1,1))
        W = (D(j,js,1,(1,-1,1))+D(j,js,-1,(1,-1,1)))/sqrt(2)
        H = (W*Z.T).applyfunc(simplify)
        S = eye(int(2*j+1))-H.T*H
        if j==3:
            f = 144*x**2-200*x+65
            char = (x-1)**2*(9*x-5)**3*f
            starts = (518,870)
        else:
            f = 62523502209*x**4-181285075188*x**3+190996876854*x**2-86462597780*x+14235133905
            char = f**2
            starts = (500,512,890,995)
        assert S.charpoly(x).as_expr().expand()==Poly(char,x).monic().as_expr()
        f = Poly(f,x)
        for a in starts:
            assert f.eval(R(a,1000))*f.eval(R(a+1,1000))<0
        # Power traces via Newton identities, including the plotted points.
        c = S.charpoly(x).all_coeffs()
        d = len(c)-1
        traces = [d]
        for k in range(1,400):
            total = sum(c[h]*traces[k-h] for h in range(1,min(d,k-1)+1))
            traces.append(-total-(k*c[k] if k<=d else 0))
        def survival(n):
            return traces[2*n-1]/(3*(2*j+1))
        short.append([survival(n) for n in range(1,6)])
        for n in (1,5,50,100):
            assert traces[2*n-1]==(S**(2*n-1)).trace()
        print("Plot data for j =",j)
        for n in list(range(1,11))+[15,20,25,30,40,50,60,70,80,90,100,125,150,175,200]:
            print(n,round(float(survival(n)),7))
    diffs = [a-b for a,b in zip(*short)]
    assert max(diffs[:4])<0<diffs[4]<R(2,10000)
    lhs = (1-R(891,1000)**2)/12
    rhs = ((1-R(870,1000)**2)*R(871,890)**9 + 4*R(556,890)**9)/21
    assert lhs>rhs
    print("Single order reversal after four periods verified.")



if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    assert pulses(3)==2 and pulses(R(7,2))==0
    crossing_check()
    for b in [(71,68,45),(91,92,57)]:
        even=recoil(0,b)
        odd=recoil(R(3,2),b)
        print("Resolved to even ratio",(1+float(odd))/(1+float(even)))
