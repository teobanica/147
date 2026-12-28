"""Reproduce the exact recoil comparison at fixed friction.

Run beside checks.py and recoil.py with Python 3.10+ and SymPy.
Reflection groups the two signs of each magnetic index for I=3/2.
No files or experimental data are downloaded.
"""
from math import lcm
from sympy import diag, Matrix, Rational as R, zeros, ones
from recoil import emission, recoil


def fold(rows,columns,mat):
    """Select the positive representative of each row and sum both target signs."""
    return Matrix([[sum(mat[i,j] for j,b in enumerate(columns)
                        if b[:-1]==v[:-1] and abs(b[-1])==v[-1])
                    for v in columns if v[-1]>0]
                   for i,u in enumerate(rows) if u[-1]>0])


def affine(ratios,even):
    """Set up the two 42 by 42 coefficient matrices of the determinant."""
    upper,lower,E = emission(R(3,2),ratios)
    n,r = E.shape
    k = {2:27135695,3:26920571,4:26602718}
    C = zeros(n,1)
    A0,A1 = zeros(r,n),zeros(r,n)
    for i,(H,m) in enumerate(upper):
        for a,(J,F,M) in enumerate(lower):
            trans = abs(m-M)==1
            if trans:
                (A1 if H==F else A0)[a,i] = E[i,a]
            C[i] += E[i,a]*k[J]**2*(R(2 if trans else 1,5)-even)
    U = fold(upper,lower,E)
    C = Matrix([C[i] for i,(H,m) in enumerate(upper) if m>0])
    Z = []
    for A in (A0,A1):
        B = fold(lower,upper,A)
        L = diag(*list(B*ones(14,1)))-B*U
        assert L.shape==(42,42) and L*ones(42,1)==zeros(42,1)
        L[:,0] = B*C
        Z.append(L)
    L0,L1 = Z
    for i in range(L0.rows):
        d = lcm(*(int(x.q) for x in list(L0[i,:])+list(L1[i,:])))
        L0[i,:] *= d
        L1[i,:] *= d
    return L0,L1


def evaluate(coef,x):
    val=0
    for a in reversed(coef):
        val=val*x+a
    return val


def crossing(ratios,left,right):
    even = recoil(0,ratios)
    odd = recoil(R(3,2),ratios)
    high = recoil(R(3,2),ratios,lambda J,F,H: 20 if F==H else 1)
    assert high < even < odd
    print("Ratios at 1 and 20", *(float((1+a)/(1+even)) for a in (odd,high)))
    L0,L1=affine(ratios,even)
    # Interpolate by forward differences at consecutive integers.
    values=[(L0+i*L1).det(method='domain-ge') for i in range(43)]
    diff=values[:]
    coef=[0]*43
    z=[R(1)]
    for i in range(43):
        for k,a in enumerate(z):
            coef[k]+=diff[0]*a
        z=[(a-i*b)/(i+1) for a,b in zip([0]+z,z+[0])]
        diff=[b-a for a,b in zip(diff,diff[1:])]
    assert all(evaluate(coef,i)==val for i,val in enumerate(values))
    assert all(a>0 for a in coef[:27]) and all(a<0 for a in coef[27:36])
    assert not any(coef[36:])
    assert evaluate(coef,left)>0>evaluate(coef,right)
    print("Signs in ascending order: 27 positive, 9 negative, 7 zero.")
    print("Unique positive zero strictly between",left,"and",right)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    crossing((71,68,45),R("9.1871"),R("9.1872"))
    crossing((91,92,57),R("10.2408"),R("10.2410"))
