"""Exact ranks for the enlarged color lists, in Fourier coordinates.

Run in this directory with Python 3 and SymPy. A separate set of
Fourier columns for each group makes the stacked map a direct sum.
"""
from functools import lru_cache
from sympy import Matrix, Rational as R, eye, sqrt, zeros
from checks import D
from lines import levels


@lru_cache(None)
def group(j, spins, blue):
    # Unit squared strength. A tuple (index,sign) on each helicity
    # denotes one signed Fourier vector divided by sqrt(2).
    if spins[0]==j-1 and len(spins)==2:
        fields = [((0,1),(1,1)),((0,1),(1,1 if spins[1]==j else -1))]
    elif spins==(j-1,):
        fields = [((0,1),(0,1))] if blue else [((0,sqrt(2)),(0,0))]
    else:
        fields = [((i,1),(i+1,1)) for i in range(len(spins))]
    count = 1+max(index for pair in fields for index,sign in pair)
    assert all(sum(sign**2 for index,sign in pair)==2 for pair in fields)
    rows = []
    for r in range(count):
        def signs(h):
            return tuple(pair[h][1] if pair[h][0]==r else 0 for pair in fields)
        rows.append(D(j,spins,1,signs(0))+D(j,spins,-1,signs(1)))
    A = Matrix.vstack(*rows)
    assert A.rank()==A.cols
    if blue:
        G = A.T*A/2 - R(1,16)*eye(A.cols)
        # Exact positive semidefinite test by symmetric elimination.
        for i in range(G.rows):
            if G[i,i]==0:
                assert all(G[i,l]==0 for l in range(i+1,G.rows))
            else:
                assert G[i,i]>0
                x = G[i+1:,i]
                G[i+1:,i+1:] -= x*x.T/G[i,i]
    return count,A.cols


def check(j,a,b,c,expected,dimension):
    low = a
    others = [j]*b+[j+1]*c
    groups = []
    while low and others:
        groups.append((j-1,others.pop(0)))
        low -= 1
    groups.extend([(j-1,)]*low)
    groups.extend(tuple(others[i:i+j]) for i in range(0,len(others),j))
    counts,columns = zip(*(group(j,spins,j==7) for spins in groups))
    odd = a*(j-1)+(b+c)*(j+1)
    assert sum(counts)==(odd+j-1)//j==expected
    assert sum(columns)==dimension
    print("Upper spin",j,"multiplicities",(a,b,c),"rank",dimension,"settings",expected)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    table = levels()
    for E,j,abc in [(27135695,3,(13,15,17)),(25376313,7,(10,6,3))]:
        assert tuple(sum(1 for L,(J,t) in table.items()
                         if L<E and J==K and t.endswith("*"))
                     for K in (j-1,j,j+1))==abc
    check(3,1,1,2,5,30)
    check(3,2,2,2,7,42)
    check(3,13,15,17,52,323)
    check(7,4,2,0,6,82)
    check(7,4,2,1,7,99)
    check(7,10,6,3,19,271)
    print("All enlarged-list checks passed.")
