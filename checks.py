#!/usr/bin/env python3
"""Numerical and exact checks for On the laser cooling of neutral gadolinium atoms.

Run with Python 3 and SymPy, with assertions enabled. All inputs are below.
Use the units cm^-1 (term values), nm (air wavelengths), and 10^6/s (rates).
The unobserved part of the rate sum and cascade recovery are left unspecified.
"""
from functools import lru_cache
from math import exp, expm1, log, log1p, pi, isclose
from sympy import Matrix, Rational as R, diag, eye, sqrt, simplify
from sympy.physics.wigner import clebsch_gordan as cg, wigner_6j

# Gd I, NIST Handbook. Ground term in order J=2,...,6.
E = (0., 215.124, 532.977, 999.121, 1719.087)
UV, BLUE, LIMIT = 27135.695, 25376.313, 49601.45


def air(wavenumber):
    """Edlen (1966) index of standard air. This checks wavelength consistency."""
    s2 = (wavenumber/1e4)**2
    n = 1 + 1e-8*(8342.13 + 2406030/(130-s2) + 15997/(38.9-s2))
    return 1e7/wavenumber/n


def levels():
    print("Conditional thermal percentages within the five 9D levels")
    for T, target in [(600, [38.76, 90.60, 1.63]), (2000, [19.04, 65.22, 14.37])]:
        w = [(2*J+1)*exp(-1.438776877*e/T) for J,e in enumerate(E, 2)]
        perc = [100*x/sum(w) for x in w]
        print(T, "K", [round(x, 4) for x in perc], "combined J=2,3,4", sum(perc[:3]))
        assert [round(x, 2) for x in (perc[0], sum(perc[:3]), perc[4])] == target

    gaps = [2*UV-x-LIMIT for x in E[:3]] + [2*BLUE-E[-1]-LIMIT]
    print("Excess energies after a second absorption", [round(x, 3) for x in gaps])
    assert [round(x, 3) for x in gaps] == [4669.940, 4454.816, 4136.963, -567.911]

    # Outred (1978), Section III, Gd I. The lower energies are inferred.
    ir = [(UV, 7416.942, 1347.8959), (BLUE, 7469.557, 1338.4015)]
    inferred = [round(u-wn, 3) for u, wn, obs in ir]
    print("Inferred IR lower energies", inferred)
    assert inferred == [19718.753, 17906.756]
    lines = [(UV-x, y) for x,y in zip(E[:3], (368.413, 371.357, 375.794))]
    lines += [(BLUE-x, y) for x,y in zip((1719.087, 7480.348, 7947.294, 11830.393, 12486.547),
                                         (422.5848, 558.6301, 573.5966, 738.0264, 775.5958))]
    lines += [(wn, obs) for u, wn, obs in ir]
    for w, obs in lines:
        print("Wavenumber, tabulated and computed air wavelength", round(w, 4), obs, round(air(w), 6))
        assert abs(air(w)-obs) < 0.002
    # Distinguish the IR wavelength quoted by Ryder from Outred's air entry.
    print("1338 nm discrepancy, Outred minus Ryder in nm", round(ir[1][2]-1338.398, 4))


def beam():
    # Nominal Gaussian in wavelength from Chavarria-Sibaja et al. (arXiv:2009.00752).
    wave = [443.063, 447.328, 447.612, 451.965]
    intensity = [2**(-4*((x-447.10)/2.1)**2) for x in wave]
    print("Relative spectral densities", list(zip(wave, intensity)))
    assert [float(format(x, ".3g")) for x in intensity] == [3.55e-5, .968, .848, 3.45e-7]

    # SI constants (CODATA 2018), nominal mass 160 u.
    h, mass = 6.62607015e-34, 160*1.66053906660e-27
    mu0, muB, a0 = 1.25663706212e-6, 9.2740100783e-24, 5.29177210903e-11
    for J, g, expected in [(2, 2.6514, 36.4), (6, 1.660, 128.4)]:
        add = mu0*(J*g*muB)**2*mass/(12*pi*(h/(2*pi))**2*a0)
        print("J, stretched moment in muB, dipole length in a0", J, J*g, add)
        assert round(add, 1) == expected
    for w in [UV-x for x in E[:3]] + [BLUE-E[-1]]:
        wavelength_m = .01/w
        speed = h/(mass*wavelength_m)
        print("Vacuum nm, directed recoil in mm/s, photon equivalents for 100 m/s",
              1e9*wavelength_m, 1e3*speed, 100/speed)
    assert round(1e3*speed, 2) == 5.90
    assert round(100/speed, -2) == 16900


def first_escape():
    # Komarovskii and Smirnov, Table 1, common factors canceled within a group.
    for values, k, target in [((71, 68, 45), 1, 1.63), ((71, 68, 45), 2, 4.09),
                              ((890, 11), 1, 81.91)]:
        mean = sum(values)/sum(values[k:])
        print("Historical weights, addressed count, mean", values, k, mean)
        assert round(mean, 2) == target
    for triple, target in [((71, 68, 45), 24.46), ((91, 92, 57), 23.75)]:
        frac = 100*triple[-1]/sum(triple)
        print("Third fraction of UV triplet (%)", frac)
        assert round(frac, 2) == target

    # C. A. Ryder, Table 6.4, printed pp. 291 and 294, column "Lawl.".
    # https://www.uwindsor.ca/people/rehse/sites/uwindsor.ca.people.rehse/files/caleb_ryder_wsu_dissertation_2011.pdf#page=313
    # Integer rate weights in 10^4/s. Channel keys are wavelength labels only.
    rates = {"422":10100, "558":112, "573":164, "738":70, "775":103, "1338":12}
    total = sum(rates.values())
    assert total == 10561
    print("A sum in 10^6/s, equivalent ns", total/100, 1e5/total)
    print("558.6301 nm ratio of Ryder and Lawler A values", 769/rates["558"])
    print("Conditional percentages", {k: 100*v/total for k,v in rates.items()})
    for n in (15000, 16900):
        print("Half survival, per-cycle loss ceiling at", n, -expm1(-log(2)/n))
    n = 16900
    loss = total
    for key, target in zip(("422", "573", "558", "775", "738"),
                           (22.91, 35.56, 57.09, 128.79, 880.08)):
        loss -= rates[key]
        p = loss/total
        logsurv = n*log1p(-p)
        print("Add", key, "remaining rate, first-exit mean, log10 P(N>16900)",
              loss/100, 1/p, logsurv/log(10))
        assert round(1/p, 2) == target
    print("Survival when only 1338 is uncovered", exp(logsurv))
    assert isclose(exp(logsurv), 4.52501523545e-9, rel_tol=1e-10)


def hyperfine():
    # Statistical populations, unpolarized light. Weights normalized separately
    # for each electronic line. H denotes the excited hyperfine quantum number.
    I = R(3, 2)
    for J, j in [(2, 3), (3, 3), (4, 3), (6, 7)]:
        weights = {}
        for f in range(4):
            for h in range(4):
                F, H = J-I+f, j-I+h
                if abs(F-H) <= 1:
                    weights[F,H] = (2*F+1)*(2*H+1)/(2*I+1)*wigner_6j(J,F,I,H,j,1)**2
        assert sum(weights.values()) == 1
        for F in (J-I+f for f in range(4)):
            assert sum(v for (u,H),v in weights.items() if u==F) == (2*F+1)/((2*I+1)*(2*J+1))
        if j==J+1:
            assert [F for (F,H) in weights if H==j+I] == [J+I]
        if (J,j) == (6,7):
            strong = sum(w for (F,H),w in weights.items() if H==F+1)
            assert len(weights) == 9 and strong == R(12352,12675)
            print("423 nm weights indexed by F,H", weights)
            print("Delta F = +1 total", strong, float(strong))


def magnetic(j):
    """Magnetic indices for integer or half-integer spin."""
    return tuple(i-j for i in range(int(2*j+1)))


@lru_cache(None)
def D(j, Js, q, signs):
    """Matrix of one helicity in the emission convention, unit amplitudes."""
    assert len(signs) == len(Js)
    basis = [(a,J,M) for a,J in enumerate(Js) for M in magnetic(J)]
    return Matrix([[signs[a]*cg(j,1,J,m,q,M) if M==m+q else 0
                    for a,J,M in basis] for m in magnetic(j)])


def one_flip(j, Js, order):
    """Four settings with only the final color changing phase, integer j."""
    stack = Matrix.vstack(*(D(j,Js,q,(1,1,s)) for q in (1,-1) for s in (1,-1)))
    G = stack.T*stack/4
    lower = (R(j+1,2*(2*j+1)), R(1,2*(j+1)), R(j,2*(2*j+1)))
    T = diag(*[x*eye(2*J+1) for x,J in zip(lower,Js)])
    # G-T is positive semidefinite by inspection of its M blocks. This
    # inequality survives congruence by any diagonal of couplings.
    H = G-T
    for a,(J,m) in enumerate(order):
        assert H[a,a] >= 0
        for b,(K,n) in enumerate(order):
            if m!=n or ((J==j+1)!=(K==j+1)):
                assert H[a,b] == 0
    for m in magnetic(j-1):
        ids = [order.index((J,m)) for J in Js[:2]]
        assert simplify(H.extract(ids,ids).det()) == 0
    for J,m in [(j-1,0),(j,j),(j,-j),(j+1,0)]:
        k = order.index((J,m))
        assert H[k,k] == 0
    if j == 3:
        assert lower == (R(2,7), R(1,8), R(3,14))
        assert stack.rank() == 21
        original = Matrix.vstack(D(3,Js,1,(1,1,1)), D(3,Js,1,(1,-1,1)),
                                 D(3,Js,-1,(1,1,1)), D(3,Js,-1,(1,1,-1)))
        assert original.rank() == 21
    return lower


def complete_triplets():
    for j in (1, 2, 3, 4, 7, R(3,2), R(5,2), R(7,2), R(9,2)):
        Js = (j-1, j, j+1)
        order = [(J,M) for J in Js for M in magnetic(J)]
        n = len(order)
        h = len(magnetic(j))
        assert n == 3*h
        minus, zero, plus = [D(j,Js,q,(1,1,1)) for q in (-1,0,1)]
        C = Matrix.vstack(minus, zero, plus)
        assert C.T*C == eye(n)
        assert Matrix.vstack(plus,minus).rank() == 2*h
        if j == 3:
            print("Gd free-axis rank, fixed-phase transverse rank", C.rank(), 2*h)
        # A four-setting sign design producing the fully diagonal Gram.
        stack = Matrix.vstack(*(D(j,Js,q,(1,s,q)) for q in (1,-1) for s in (1,-1)))
        diagvals = [(1-cg(j,1,J,M,0,M)**2)/2 for J,M in order]
        assert stack.T*stack/4 == diag(*diagvals)
        bounds = tuple(min(v for (K,_),v in zip(order,diagvals) if K==J) for J in Js)
        if isinstance(j, int):
            assert bounds == one_flip(j, Js, order)
            upper = sum((m-j)%2 != 0 for m in magnetic(j))
            lower = sum((m-j)%2 == 0 for J,m in order)
            assert (lower, upper) == (3*j+1, j)
        else:
            assert bounds == ((2*j+1)/(8*j), 1/(2*(j+1)), (2*j+1)/(8*(j+1)))
            # The first two helicities leave the row space of D_0 as kernel.
            # The third setting is a transverse linear field, middle color flipped.
            linear = (D(j,Js,1,(1,-1,1))+D(j,Js,-1,(1,-1,1)))/sqrt(2)
            assert (linear*zero.T).rank() == h
            assert Matrix.vstack(plus, minus, linear).rank() == n
        print("j =", j, "block minima", bounds, "three-setting free-axis rank", n)


def extra_colors():
    # Three UV colors and one IR, ordered as in the paper.
    def uv(q,p):
        return D(3,(2,3,4,4),q,p)
    a,b,c,d = (1,1,1,1), (1,1,1,-1), (1,1,-1,1), (1,1,-1,-1)
    first = Matrix.vstack(uv(1,a), uv(1,b), uv(-1,a), uv(-1,c))
    stack = Matrix.vstack(first, (uv(1,d)+uv(-1,d))/sqrt(2))
    assert first.rank() == 28 and stack.shape == (35,30) and stack.rank() == 30
    rows = stack.T.rref()[1]
    assert list(rows) == list(range(28))+[29,33]
    print("Four-color UV rank 30. A nonsingular row selection (one-based)")
    print([x+1 for x in rows])

    # Six colors ordered (422,573),(558,775),(738,1338).
    def blue(q,p):
        return D(7,(6,7,6,7,6,6),q,p)
    S = [(1,1,1),(1,-1,1),(1,1,-1)]
    assert abs(Matrix(S).det()) == 4
    stack = Matrix.vstack(*(blue(q,(x,x,y,y,z,q*z)) for q in (1,-1) for x,y,z in S))
    assert stack.shape == (90,82) and stack.rank() == 82
    for M in range(-6,7):
        B = Matrix([[cg(7,1,J,M-q,q,M) for J in (6,7)] for q in (1,-1)])
        assert B.det() != 0
    print("Six-color 423 rank 82")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running Python without -O.")
    levels()
    beam()
    first_escape()
    hyperfine()
    complete_triplets()
    extra_colors()
    print("All checks passed.")
