#!/usr/bin/env python3
"""Offline checks for the infrared assignments and phase schedules.

Run python3 -B extensions.py with checks.py beside this file and SymPy
installed. Assertions must be enabled. All Grams use equal setting weights,
unit color couplings and a common transverse polarization per setting.
"""
from sympy import Matrix, Rational as R, diag, eye, sqrt, zeros, symbols, expand, kronecker_product
from checks import BLUE, UV, D, magnetic


def infrared():
    """Compare Ritz differences to the Outred (1978) lines, all in cm^-1."""
    # NIST ASD term values, observed IR wavenumber, quoted uncertainty, residual.
    data = [(UV, "19718.720", "7416.942", "0.07", "0.033"),
            (BLUE, "17906.737", "7469.557", "0.10", "0.019")]
    for upper, lower, measured, uncertainty, residual in data:
        ritz = R(str(upper)) - R(lower)
        delta = ritz - R(measured)
        assert delta == R(residual) and abs(delta) < R(uncertainty)
        print(f"Ritz {float(ritz):.3f}, observed {measured}, "
              f"Ritz minus observed {float(delta):+.3f} cm^-1")
    # This tests wavelength consistency only. No line strength follows from it.


def fourier_gram(j, Js, n, groups):
    """Average n settings per group by exact character orthogonality.

    A term (q, signs, powers) contributes color a with amplitude
    signs[a] * exp(2 pi i r powers[a]/n) in helicity q, r=0,...,n-1.
    Normalize each common polarization to unit norm. Only pairs with
    matching powers modulo n survive, so all arithmetic below is real.
    """
    size = sum(2*J+1 for J in Js)
    G = zeros(size)
    for terms in groups:
        assert len({q for q, _, _ in terms}) == len(terms)
        for t in range(n):
            A = zeros(2*j+1, size)
            for q, signs, powers in terms:
                assert len(signs) == len(powers) == len(Js)
                mask = tuple(s if p % n == t else 0 for s, p in zip(signs, powers))
                if any(mask):
                    A += D(j, Js, q, mask)
            G += A.T*A/(len(terms)*len(groups))
    return G


def pair(j):
    """Exact minimum of the two-color (j-1,j) circular average."""
    Js = (j-1, j)
    A = Matrix.vstack(*(D(j, Js, q, (1, 1)) for q in (1, -1)))
    G = A.T*A/2
    basis = [m for J in Js for m in magnetic(J)]
    bound = R(1, 2*(j+1))
    # Every block is at most 2 by 2. Compare trace and determinant to
    # their predicted values, including the stretched singleton blocks.
    for a, b in G.todok():
        assert basis[a] == basis[b]
    for m in magnetic(j):
        ids = [k for k, M in enumerate(basis) if M == m]
        B = G.extract(ids, ids)
        low = R((j+1)**2-m**2, 2*(j+1)*(2*j+1))
        if abs(m) == j:
            assert B == eye(1)*bound and low == bound
        else:
            assert B.trace() == low + R(1, 2) and B.det() == low/2
            assert low > bound
    # The two stretched columns require opposite helicities. Their diagonal
    # sum for any normalized polarization is 2*bound, giving an upper bound
    # on the smallest eigenvalue of any equally coupled transverse schedule.
    for q in (1, -1):
        C = D(j, (j,), q, (1,))
        assert (C[:, 0].dot(C[:, 0]) + C[:, -1].dot(C[:, -1])) == 2*bound
    return G


def single(j, M):
    """Diagonal entry for an isolated J=j+1 color."""
    return R(j*(j+1)+M**2, 2*(j+1)*(2*j+1))


def ultraviolet():
    j = 3
    Js = (2, 3, 4, 4)
    # Circular q=+1 and -1, each with (1,1,w^r,w^(2r)), w^3=1.
    groups = [((q, (1,)*4, (0, 0, 1, 2)),) for q in (1, -1)]
    G = fourier_gram(j, Js, 3, groups)
    B = diag(*(single(j, M) for M in magnetic(j+1)))
    assert G == diag(pair(j), B, B)
    assert min(B.diagonal()) == R(3, 14) > R(1, 8)
    print("UV + IR, six settings, dimension", G.rows, "minimum 1/8, singles 3/14")


def blue():
    j = 7
    Js = (6, 7, 6, 7, 6, 6)
    # For X and Y use helicity vectors (1,s)/sqrt(2), s=+1 and -1.
    # Color 6 gains the extra sign s. Overall optical phases cancel.
    groups = []
    for s in (1, -1):
        signs = (1, 1, 1, 1, 1, s)
        powers = (0, 0, 1, 1, 2, 2)
        groups.append(((1, signs, powers), (-1, tuple(s*x for x in signs), powers)))
    G = fourier_gram(j, Js, 3, groups)
    P = pair(j)
    C, E = (D(j, (6,), q, (1,)) for q in (1, -1))
    X, Y = (C+E)/sqrt(2), (C-E)/sqrt(2)
    U = kronecker_product(Matrix([[1, 1], [1, -1]])/sqrt(2), eye(13))
    T = diag(eye(2*P.rows), U)
    assert (T.T*G*T).applyfunc(expand) == diag(P, P, X.T*X, Y.T*Y)
    # Both linear fields have the spectrum of the q=0 field.
    Z = D(j, (6,), 0, (1,))
    Z2 = Z.T*Z
    assert Z2.is_diagonal() and min(Z2.diagonal()) == R(13, 105) > R(1, 16)
    for L in (X, Y):
        assert (L.T*L).charpoly().all_coeffs() == Z2.charpoly().all_coeffs()
    print("Blue, six settings, dimension", G.rows, "minimum 1/16, X and Y 13/105")


def five_phase():
    """Doubled J=j+1 with a fifth root of unity, checked for j=6,...,9."""
    a, b = symbols("a b")
    polynomial = (3*b**4 + (10*a**2-2*a-11)*b**2 +
                  3*a**4-14*a**3-9*a**2-12*a-4)
    # Derive the scaled determinant from the two Clebsch-Gordan weights.
    # The shifted expression is positive for a >= 6 and all real b.
    t = symbols("t")
    diagonal = lambda M: 2*(a*(a+1) + M**2 - (2*a+1))
    cross = (a+b+1)*(a+b+2)*(a-b+1)*(a-b+2)
    assert expand(diagonal(b+1)*diagonal(b-1)-cross-polynomial) == 0
    shifted = (3*b**4 + (10*t**2+118*t+337)*b**2 +
               3*t**4+58*t**3+387*t**2+960*t+464)
    assert expand(polynomial.subs(a, 6+t)-shifted) == 0
    # The m=0 determinant is negative for the smaller spins.
    assert [polynomial.subs({a:j, b:0}) for j in (3, 4, 5)] == [-256, -324, -164]
    for j in (6, 7, 8, 9):
        Js = (j-1, j, j+1, j+1)
        # Signs all positive. Multiply the color phases (v^2r,v^2r,1,v^-r)
        # by helicity amplitudes (1,v^r)/sqrt(2) before averaging.
        groups = [((1, (1,)*4, (2, 2, 0, -1)), (-1, (1,)*4, (3, 3, 1, 0)))]
        G = fourier_gram(j, Js, 5, groups)
        P = pair(j)
        H = G[P.rows:, P.rows:]
        assert G == diag(P, H)
        d = 2*j+3
        bound = R(1, 2*(j+1))
        assert list(H.diagonal()) == [single(j, M) for M in magnetic(j+1)]*2
        assert min(H.diagonal()) > bound
        # The only surviving cross terms have M1=m+1, M2=m-1.
        pairs = [(m+j+2, d+m+j) for m in magnetic(j)]
        assert {(u, v) for u, v in H.todok() if u < v} == set(pairs)
        scale = 16*(j+1)**2*(2*j+1)**2
        values = []
        for m, ids in zip(magnetic(j), pairs):
            det = (H.extract(ids, ids)-bound*eye(2)).det()
            value = polynomial.subs({a:j, b:m})
            assert scale*det == value > 0
            values.append(value)
        assert min(values) == polynomial.subs({a:j, b:0})
        print("Five settings, j =", j, "minimum", bound, "least scaled determinant", min(values))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running Python without -O.")
    infrared()
    ultraviolet()
    blue()
    five_phase()
    print("All extension checks passed.")
