#!/usr/bin/env python3
"""Exact five-setting checks for On the laser cooling of neutral gadolinium atoms.

Run python3 -B designs.py beside checks.py. All computations use SymPy.
The order of each field row is (+,-) for each of the four colors in turn.
"""
from sympy import (
    I, Matrix, Rational as R, chebyshevt, diag, expand, eye, floor,
    kronecker_product, simplify, sqrt, symbols, zeros
)
from checks import D, magnetic


def gram(j, field):
    """Contract the computed field Gram with the actual dipole matrices."""
    spins = (j-1, j, j+1, j+1)
    blocks = [D(j, spins, q, tuple(int(a == b) for b in range(4)))
              for a in range(4) for q in (1, -1)]
    assert field.shape == (8, 8) and field == field.H
    G = zeros(blocks[0].cols)
    for (a, b), value in field.todok().items():
        G += value*(blocks[a].T*blocks[b])
    return G.applyfunc(expand)


def first_pair(G, j):
    """Check the block lower bound, including unequal strength scaling."""
    M = magnetic(j-1) + magnetic(j)
    h0 = R(j+1, 2*(2*j+1))
    h1 = R(1, 2*(j+1))
    n = len(M)
    assert G[:n,n:].is_zero_matrix and G[n:,:n].is_zero_matrix
    H = G[:n,:n]-diag(h0*eye(2*j-1), h1*eye(2*j+1))
    assert all(M[a] == M[b] for a,b in H.todok())
    assert min(H.diagonal()) == 0
    for m in magnetic(j):
        ids = [a for a, x in enumerate(M) if x == m]
        assert H.extract(ids,ids).det() == 0
    return G[n:,n:]


def common_field():
    """Compute angular moments and independently form the five actual rows."""
    cosines = [1, (sqrt(10)+2)/6, (sqrt(10)-2)/6]
    weights = [R(2,9), (35-sqrt(10))/180, (35+sqrt(10))/180]
    assert min(weights) > 0
    rows, pw, moments = [], [], []
    for k in range(5):
        val = sum(weights[abs(s)]*(-1)**(abs(s)*k)*
                  chebyshevt(k,cosines[abs(s)]) for s in range(-2,3))
        moments.append(expand(val))
    assert moments == [1, 0, 0, 0, R(1,3)]
    for s in range(-2,3):
        c = cosines[abs(s)]
        h = (1 if s >= 0 else -1)*sqrt(1-c*c)
        z = (-1)**abs(s)*(c+I*h)
        assert expand(z*z.conjugate()) == 1
        assert expand(c*c+h*h) == 1
        rows.append([a*b for a in (1, 1, z, z.conjugate()) for b in (c,I*h)])
        pw.append(weights[abs(s)])
    W = Matrix(rows)
    field = (W.H*diag(*pw)*W).applyfunc(expand)
    T = Matrix([[2,1],[-1,-2]])/3
    target = diag(kronecker_product(Matrix.ones(2),eye(2)),eye(4))
    target[4:6,6:8] = T
    target[6:8,4:6] = T.T
    assert field == target/2
    print("Signed cosine moments", moments, "and field Gram verified")
    return field


def chains(j, field):
    """Recover every chain from the dipole Gram and check its exact pivots."""
    H = first_pair(gram(j,field),j)
    n = 2*j+3
    bound = R(1,2*(j+1))
    F = 12*(j+1)*(2*j+1)*(H-bound*eye(2*n))
    B, X = F[:n,:n], F[:n,n:]
    assert F == diag(B,B)+Matrix.vstack(
        Matrix.hstack(zeros(n),X), Matrix.hstack(X.T,zeros(n)))
    K = lambda m: (j+m)*(j+1+m)
    M = magnetic(j+1)
    assert B == diag(*[6*(j*j-j-1+m*m) for m in M])
    cross = diag(*[4*(2*j+1)*m for m in M])
    for i, m in enumerate(M[2:],2):
        cross[i,i-2] = sqrt(K(m)*K(2-m))
        cross[i-2,i] = -cross[i,i-2]
    assert X == cross
    minima = []
    for parity in (0,1):
        ids = list(range(parity,n,2))
        signs = diag(*[(-1)**k for k in range(len(ids))])
        Y = X.extract(ids,ids)*signs
        assert Y == Y.T
        for sign in (1,-1):
            L = B.extract(ids,ids)+sign*Y
            pivots = []
            for k, i in enumerate(ids):
                m = M[i]
                q = R(6*(j*j-j-1+m*m)+sign*(-1)**k*4*(2*j+1)*m)
                assert q == L[k,k]
                if k:
                    assert K(m)*K(2-m) == L[k,k-1]**2
                    q -= K(m)*K(2-m)/pivots[-1]
                assert q.is_Rational and q > 0
                pivots.append(q)
            minima.append(int(floor(min(pivots))))
    expected = {4:[8,4,3,13],5:[28,33,41,26]}
    assert minima == expected[j]
    print("Common polarization, j =", j, "least pivot floors", minima,
          "optimal minimum", bound)


def high_spins():
    """Verify the uniform diagonal-dominance estimate from j=6 onward."""
    j,m,u = symbols("j m u")
    K = lambda x: (j+x)*(j+1+x)
    d = lambda x,s: 6*(j*j-j-1+x*x)+4*s*(2*j+1)*x
    formulas = {
        -1:32*m**4+(16*j*j-16*j-92)*m*m+32*j*(j**3-6*j*j+3*j+2),
        1:32*m**4+(16*j*j-208*j-188)*m*m+32*(j**4-j)
    }
    for s,poly in formulas.items():
        lhs = d(m+1,s)*d(m-1,-s)-4*K(m+1)*K(1-m)
        assert expand(lhs-poly) == 0
    # Positive diagonal via negative discriminant in the magnetic index.
    assert all(c > 0 for c in expand((36*(j*j-j-1)-4*(2*j+1)**2)
                                      .subs(j,u+4)).as_poly(u).all_coeffs())
    assert all(c > 0 for c in expand(formulas[-1].subs(j,u+6)).as_poly(u,m).coeffs())
    # u=j-6 is an integer. The coefficient 16u(u-1)-860 is at least -860.
    plus = expand(formulas[1].subs(j,u+6))
    assert expand(plus.coeff(m,2)-16*u*(u-1)) == -860
    assert all(c >= 0 for c in (plus.subs(m,0)-41280).as_poly(u).all_coeffs())
    assert 860**2 < 4*32*41280
    print("Uniform scaled diagonal dominance verified for all integers j >= 6")


def independent():
    """Five phases with different polarizations at j=3."""
    p = symbols("p")
    K = lambda m: (3+m)*(4+m)
    d = lambda m: p*K(m+1)+(1-p)*K(-m-1)-6*(1-p)
    targets = [0,12*(1-p)*(13*p-2),12*(1-p)*(53*p-7),36*(1-p)*(41*p-4)]
    for m in range(4):
        assert expand(d(m)*d(-m)-p**2*K(m+1)*K(1-m)-targets[m]) == 0
    p0 = R(2,13)
    # Represent weighted field columns by their coordinates in the
    # orthonormal five-point Fourier basis. No numerical roots are needed.
    f = [eye(5)[:,k] for k in range(5)]
    U = Matrix.hstack(sqrt(p0)*f[0],sqrt(1-p0)*f[1])
    V = Matrix.hstack(sqrt(1-p0)*f[4],-sqrt(p0)*f[0])
    Y = Matrix.hstack(f[2],f[3])/sqrt(2)
    W = Matrix.hstack(Y,Y,(U+V)/sqrt(2),(U-V)/sqrt(2))
    # Each color has unit norm before weighting in each physical setting.
    # Check every Fourier coefficient of the squared row norms.
    for a in range(4):
        C = W[:,2*a:2*a+2]
        for k in range(5):
            val = sum(C[r,q]*C[(r+k)%5,q] for r in range(5) for q in (0,1))
            assert simplify(val) == int(k==0)
    H = first_pair(gram(3,W.T*W),3)
    S = kronecker_product(Matrix([[1,1],[1,-1]])/sqrt(2),eye(9))
    bound = 6*(1-p0)/56
    assert bound == R(33,364)
    F = (56*(S.T*H*S-bound*eye(18))).applyfunc(expand)
    pairs = [(m+5,m+12) for m in range(-3,4)]
    assert {(a,b) for a,b in F.todok() if a<b} == set(pairs)
    assert min(F.diagonal()) > 0
    for m, ids in zip(range(-3,4),pairs):
        B = F.extract(ids,ids)
        assert B[0,0] == d(m).subs(p,p0) and B[1,1] == d(-m).subs(p,p0)
        det = B.det()
        assert det == expand(targets[abs(m)]).subs(p,p0) >= 0
        assert (det==0) == (abs(m) <= 1)
    print("Independent polarization, j = 3, last-pair minimum", bound)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running Python without -O.")
    F = common_field()
    for j in (4,5):
        chains(j,F)
    high_spins()
    independent()
    print("All five-setting checks passed.")
