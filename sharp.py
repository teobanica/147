#!/usr/bin/env python3
"""Exact spin-4 obstruction checks for On the laser cooling of neutral gadolinium atoms.

Run with Python 3 and SymPy. All inputs are in this file. The checks use
the dipole coefficients directly and verify the algebraic bounds in the paper.
"""
from sympy import (
    Matrix, Rational as R, conjugate, diff, expand, factor, simplify, sqrt,
    symbols, zeros
)
from sympy.physics.wigner import clebsch_gordan


def eq(left, right):
    assert simplify(left-right) == 0, (left,right)


def clebsch(J, M, q):
    """The real convention has a minus on the middle positive helicity.
    We change one overall sign on the middle color to put it on the negative.
    """
    return (1 if J==4 else -1)*clebsch_gordan(3,1,J,M-q,q,M)


def sharp():
    mu = R(66,13)
    eps,delta,x,y,k = symbols("eps delta x y k",real=True)
    r,F,G,H = symbols("r F G H")
    a = R(2,13)+eps/2-delta/12
    d = R(11,13)+delta/12+y
    c = d-2*y
    eq((2-mu/12)*2-2,R(15,13))
    Rmat = Matrix([[1+x,r],[conjugate(r),1-x]])
    Wmat = Matrix([[a+d,F],[conjugate(F),a+c]])
    eq((Rmat.adjugate()*Wmat).trace()-2*Rmat.det(),
       eps-2*x*(y-x)-conjugate(r)*F-r*conjugate(F)+2*conjugate(r)*r)
    for m in range(-3,4):
        for q in (-1,1):
            eq(sqrt(56)*clebsch(4,m+q,q),sqrt((4+m*q)*(5+m*q)))

    # Coordinates in output order z=Xu=Yv, Yu, Xv.
    image = Matrix([[a,G,H],[conjugate(G),d,0],[conjugate(H),0,c]])
    # The unrecorded inner product (Yu)^*Xv does not enter the tests.
    X = Matrix([[1,0],[0,0],[0,1]])
    Y = Matrix([[0,1],[1,0],[0,0]])
    def output(A,m):
        return sqrt(56)*sum((clebsch(4,m+q,q)*Z*A.get(m+q,zeros(2,1))
                              for q,Z in [(1,X),(-1,Y)]),zeros(3,1))
    def form(A,B):
        out = sum((output(A,m).H*image*output(B,m))[0] for m in range(-3,4))
        cost = mu*sum((A[j].H*Rmat*B[j])[0] for j in A.keys()&B.keys())
        return expand(out-cost)
    u,v = Matrix([1,0]), Matrix([0,1])
    T,P,Q = {1:u,-1:-v}, {3:u}, {-3:v}
    eq(form(T,T),delta)
    eq(form(P,P),42*a-mu*(1+x))
    eq(form(Q,Q),42*a-mu*(1-x))
    eq(form(P,Q),0)
    eq(form(P,T),sqrt(252)*G)
    eq(form(Q,T),-sqrt(252)*H)
    U,V = {2:k*u,0:-v}, {0:u,-2:-k*v}
    plus,minus = form(U,U),form(V,V)
    eq(plus,(30*k**2+12-2*sqrt(360)*k)*a+2*k**2*d+12*c
       -mu*(k**2*(1+x)+1-x))
    eq(minus,plus.subs({x:-x,y:-y}))
    k1,k2 = 3*sqrt(10)/4,2*sqrt(10)/5
    for test,sign in [(plus,-1),(minus,1)]:
        eq(test.subs(k,k1)*2,
           R(363,4)*eps-R(45,4)*delta+sign*(R(3,2)*y+R(37,4)*mu*x))
    assert 363/(37*mu)<2
    rhs=R(49,286)+15*eps/22+delta/33-9*x/26
    eq(plus.subs(k,k2),R(44,5)*(rhs-y))
    bound=rhs.subs(delta,R(121,15)*eps-37*mu*x/45)
    # The coefficients of the slack are positive for x,eps >= 0.
    assert all(t>0 for t in (R(1,5)+eps-2*x/5-bound).as_poly(eps,x).coeffs())
    p = 2*x*(R(1,5)+eps-7*x/5)
    eq(diff(p,x).subs(x,2*eps),R(2,5)*(1-23*eps))
    eq(R(4,5)*eps-p.subs(x,2*eps),R(36,5)*eps**2)
    maximum = R(5,14)*(R(1,5)+eps)**2
    eq(factor(maximum-p),R(14,5)*(x-R(5,14)*(R(1,5)+eps))**2)
    for endpoint in [R(1,23),R(15,13)]:
        assert maximum.subs(eps,endpoint)<=R(4,5)*endpoint
    eq((84*a-2*mu)/504,R(1,182)+eps/12-delta/72)
    eq(eps**2/8-delta*(eps/12-delta/72),(delta-3*eps)**2/72)
    assert R(121,15)/182==R(121,2730)
    assert R(121,2730)+R(15,104)<R(1,5)
    eq(mu/56/2,R(33,728))
    eq(R(1,8)/(mu/56),R(91,66))
    print("Three-dimensional bound 33/728 times the total squared strength verified.")


def limiting():
    h,z,r=symbols("h z r",positive=True)
    eq(R(3,14)*56,12)
    eq(clebsch(3,0,1),-clebsch(3,0,-1))
    eq(clebsch(4,0,1),clebsch(4,0,-1))
    eq((clebsch(3,1,-1)/clebsch(3,3,1))**2,R(5,3))
    eq((clebsch(3,1,1)/clebsch(3,-1,-1))**2,1)
    eq(r**2+1/r-r-1,(r-1)**2*(r+1)/r)
    def energy(M):
        return expand(sum((clebsch(3,M,q)/sqrt(b)
                           +sqrt(56*b)*z*clebsch(4,M,q))**2
                          for q,b in ((1,h),(-1,1-h)))-12*z*z)
    A,B = energy(1),energy(3)
    for M in (1,3):
        eq(energy(-M),energy(M).subs({h:1-h,z:-z}))
    eq(A,1/(2*h)+5/(12*(1-h))+2*sqrt(R(5,2))*z+(14*h-6)*z**2)
    eq(B,1/(4*h)+sqrt(42)*z+(42*h-12)*z**2)
    mn,mx=R(3,7),R(4,7)
    assert 14*mn-6==0 and 14*mx-6==2
    eq(diff(A.subs(z,0),h,2),1/h**3+R(5,6)/(1-h)**3)
    assert max(A.subs({z:0,h:t}) for t in (mn,mx))==R(91,48)
    eq(A.subs(z,-sqrt(R(5,2))/2)-A.subs(z,0),-R(5,2)+R(5,8)*(14*h-6))
    assert R(91,48)-R(5,4)==R(31,48)
    opt=-sqrt(42)/(2*(42*h-12))
    eq(B.subs(z,opt),-3/(h*(42*h-12)))
    assert 42*mn-12>0 and -3/(mx*(42*mx-12))==-R(7,16)
    assert R(31,48)-R(7,16)*R(5,3)<0
    print("Equal limiting spin-4 colors cannot saturate with five settings.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    sharp()
    limiting()
