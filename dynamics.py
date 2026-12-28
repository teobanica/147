#!/usr/bin/env python3
"""Independent matrix checks for the pulses, force and resolved lines.

Requires Python 3 and SymPy with checks.py beside this script.
All entries used in the tests are exact. No data downloads are needed.
"""
from math import exp, log1p
from sympy import (
    I, Matrix, Rational as R, diag, diff, eye, expand, simplify,
    sqrt, symbols, zeros, kronecker_product
)
from sympy.physics.wigner import wigner_6j
from checks import D, magnetic

Js = (2, 3, 4)
basis = [(J,M) for J in Js for M in magnetic(J)]
N = len(basis)


def pulses():
    """Compute full-transfer no-emission products directly in the ground basis."""
    unit = (1, 1, 1)
    flip = (1, 1, -1)
    def no_emission(q, signs):
        A = D(3, Js, q, signs)
        assert A*A.T == eye(7)
        K = eye(N)-A.T*A
        assert K*K == K
        return K
    P, Q = (no_emission(-1,s)*no_emission(1,s) for s in (unit,flip))
    Z = D(3, Js, 0, unit)
    T = diag(eye(5),eye(7),-eye(9))
    assert P == Z.T*Z and Q == T*P*T
    assert no_emission(0,unit)*P == zeros(N)
    overlaps = Z*T*Z.T
    assert overlaps == diag(R(1,2),R(1,7),-R(1,14),-R(1,7),
                            -R(1,14),R(1,7),R(1,2))
    K = eye(N)
    for n in range(1,7):
        K = (P if n%2 else Q)*K
        B = K.T*K
        # The initial projection is P. Compress the product to its seven rows.
        assert B == Z.T*(overlaps**(2*n-2))*Z
        worst = max((Z*B*Z.T).diagonal())
        assert worst == R(1,4)**(n-1)
        print(2*n, 'pulses, minimum probability of a photon', 1-worst)


def recycled():
    """Lower bound with prompt conditional recycling and perfect pulses."""
    l, n, loss = 20500, 15000, 4e-5
    mean = l*3/4
    tail_bound = exp(-(mean-n)**2/(2*mean))
    joint_bound = exp(n*log1p(-loss))*(1-tail_bound)
    assert mean == 15375 and .543 < joint_bound < .544
    print("Prompt recycling lower bound",joint_bound)


def force():
    """Compare direct coherence traces to the diagonal force formula.

    Units hbar=1. Use unequal k, strengths, detunings, a coherent input
    and different diagonal propagation phases in the two directions.
    """
    z, k, v, g = symbols("Delta k v gamma",real=True)
    L = lambda x: g/(g*g+x*x)
    b = k*(L(z+k*v)-L(z-k*v))/v
    closed = -4*g*z*k**2/((g*g+(z-k*v)**2)*(g*g+(z+k*v)**2))
    assert simplify(b-closed) == 0
    assert simplify(closed.subs(v,0)+4*g*z*k*k/(g*g+z*z)**2) == 0
    assert simplify(diff(closed.subs(v,0),z).subs(z,-g/sqrt(3))) == 0
    h = [R(2,7),R(1,8),R(3,14)]
    assert [R(6,97)/x for x in h] == [R(p,97) for p in (21,48,28)]
    U = lambda a: diag(*[x*eye(2*J+1) for J,x in zip(Js,a)])
    K = U((5,4,3))
    Delta = U((-1,-2,-4))
    C = U((1,2,3))
    X = Matrix([i%4-1+I*(i%3-1) for i in range(N)])
    rho = (X*X.H/expand((X.H*X)[0])).applyfunc(expand)
    assert rho.trace() == 1 and rho[0,2] != 0
    designs = [D(3,Js,q,(1,e,q))*C for q in (-1,1) for e in (-1,1)]
    G = sum((A.T*A for A in designs), zeros(N))/4
    assert G.is_diagonal()
    for vel in (R(-2,3),0,R(1,3),R(2,3)):
        gam = 2
        total = 0
        for sign in (-1,1):
            phase = U((1,sign*I,-1))
            Rmat = (gam*eye(N)-I*(Delta-sign*vel*K)).inv()
            for A0 in designs:
                A = A0*phase
                Y = -I*A*Rmat*rho
                dY = -A*(Delta-sign*vel*K)*Rmat*rho
                assert (dY+gam*Y+I*A*rho).applyfunc(expand) == zeros(7,N)
                derivative = sign*I*A*K
                tr = expand((derivative.H*Y).trace())
                total -= (tr+tr.conjugate())/8
        lor = lambda x: gam/(gam**2+x**2)
        predicted = sum(rho[a,a]*G[a,a]*K[a,a]*
                        (lor(Delta[a,a]-K[a,a]*vel)-lor(Delta[a,a]+K[a,a]*vel))
                        for a in range(N))
        assert simplify(total-predicted) == 0
        assert (total==0 if vel==0 else total*vel<0)
        print("Velocity",vel,"direct mean force",float(total))


def odd():
    j, H = 3, R(7,2)
    result = [wigner_6j(J,J+R(1,2),R(3,2),H,j,1)**2 for J in Js]
    assert result == [R(1,49),R(2,147),R(11,864)]
    print("Selected squared 6j symbols",result)


def doubled():
    """Quadratic forms for independent polarizations on the two outside copies."""
    j,m,t = symbols("j m t")
    d = 5*j*j-11*j-3
    K = lambda M: (j+M)*(j+1+M)
    s = 5*(2*j+1)
    U = K(m+1)+4*K(-m-1)-s
    V = 4*K(m-1)+K(1-m)-s
    assert expand(U-d-5*m**2-(7-6*j)*m) == 0
    assert expand(V-d-5*m**2+(7-6*j)*m) == 0
    P = U*V-K(m+1)*K(1-m)
    assert expand(P-(d*d-(j+1)**2*(j+2)**2+(16*j*j-20*j-74)*m*m+24*m**4)) == 0
    # Positivity of every coefficient in powers of t=j-4 and m^2.
    assert all(c>0 for c in P.subs(j,4+t).as_poly(t,m).coeffs())
    # Directly resolve the five Fourier components of the setting stack.
    # This avoids algebraic numbers of degree four.
    for j in (4,5,6):
        spins = (j-1,j,j+1,j+1)
        basis = [(a,M) for a,J in enumerate(spins) for M in magnetic(J)]
        order = len(basis)
        d0 = 2*j+3
        f = lambda q,a: D(j,spins,q,a)
        channels = [
            (f(1,(0,0,1,1))+f(-1,(0,0,-1,1)))/sqrt(10),
            2*f(-1,(0,0,1,1))/sqrt(10),
            f(1,(1,1,0,0))/sqrt(2),
            f(-1,(1,1,0,0))/sqrt(2),
            2*f(1,(0,0,1,-1))/sqrt(10)]
        G = sum((A.T*A for A in channels),zeros(order))
        S = diag(eye(order-2*d0),kronecker_product(Matrix([[1,1],[1,-1]])/sqrt(2), eye(d0)))
        B = (S.T*G*S-R(1,2*(j+1))*eye(order)).applyfunc(expand)
        assert min(B.diagonal()) == 0
        edges = [(i,k) for i,k in B.todok() if i<k]
        assert len({i for e in edges for i in e}) == 2*len(edges)
        assert all(B.extract(e,e).det() >= 0 for e in edges)
        print("Five settings with independent polarizations, j =",j,"attain",R(1,2*(j+1)))
    r = symbols('r')
    assert expand(60*(7*(1+r)/6-7*r/4+(r-1)*(7+r)/20)) == 3*r*r-17*r+49
    assert 17**2 < 4*3*49


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    pulses()
    recycled()
    force()
    odd()
    doubled()
    print("All pulse, force, hyperfine and extra polarization checks passed.")
