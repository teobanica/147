#!/usr/bin/env python3
"""Periodic pumping of the closed ultraviolet triplet.

Run python3 -B periodic.py beside checks.py with NumPy, SciPy and SymPy.
All 28 levels and all coherences are retained. The trace and positivity tests,
force balance and finite difference are numerical checks, not interval bounds.
Rates and strengths are illustrative choices, not measured branching fractions.
"""
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply
from checks import D, E, UV

# Units Gamma=1, hbar=1, k_2=1. The vacuum wave number ratios follow from
# the level differences in cm^{-1}. All three optical block amplitudes are 1.
J = (2, 3, 4)
n = np.array([2*j+1 for j in J])
rates = np.array([1/3, 1/3, 1/3])
k = (UV - np.array(E[:3]))/UV
kg = np.repeat(k, n)
A = k @ rates
# Each setting has helicity q and phases (1, epsilon, q).
settings = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
tau = 2.
N = 28
L = N*N
Id = sp.eye(N, format="csr")
Pe = np.diag([0.]*21 + [1.]*7)
K = np.diag(np.r_[kg, np.zeros(7)])


def kron(a, b):
    return sp.kron(a, b, format="csr")


def commutator(h):
    # Row-major vectorization of -i[h,rho].
    return -1j*(kron(h, Id)-kron(Id, h.T))


def dissipator():
    # Decays are separated by final level and spontaneous polarization.
    result = -(kron(Pe, Id)+kron(Id, Pe))/2
    total = np.zeros((N, N))
    for j, rate in zip(J, rates):
        flags = tuple(int(i == j) for i in J)
        for pol in (-1, 0, 1):
            jump = np.zeros((N, N))
            b = np.asarray(D(3, J, pol, flags), float)
            jump[:21, 21:] = np.sqrt(7*rate/(2*j+1))*b.T
            total += jump.T @ jump
            result += kron(jump, jump.conjugate())
    assert np.allclose(total, Pe)
    return result


DECAY = dissipator()
DERIV = commutator(-K)  # dH/du = -K along detunings d_J=-u*k_J.


def matrices(u, tangent):
    mats = []
    for q, eps in settings:
        d = np.asarray(D(3, J, q, (1, eps, q)), float)
        h = -u*K.copy()
        h[21:, :21] = d
        h[:21, 21:] = d.T
        generator = commutator(h) + DECAY
        # The second observable is the mechanical force for sigma=+1,
        # i.e. -2 Im Tr((D_s diag(k_J))^* Y), independently of the
        # population-balance formula. For Tr(O rho) flatten O^t.
        force = np.zeros((N, N), complex)
        force[21:, :21] = -1j*d*kg
        force[:21, 21:] = force[21:, :21].conj().T
        rows = sp.csr_matrix([Pe.ravel(), force.T.ravel()])
        aug = sp.bmat([[generator, None], [rows, sp.csr_matrix((2, 2))]],
                      format="csr")
        if tangent:
            delta = sp.block_diag((DERIV, sp.csr_matrix((2, 2))), format="csr")
            aug = sp.bmat([[aug, None], [delta, aug]], format="csr")
        mats.append(tau*aug)
    return mats


def periodic(u, tangent=False, start=None):
    """Fixed point iteration, differentiating the evolution when requested."""
    mats = matrices(u, tangent)
    x = np.zeros((2 if tangent else 1, L+2), complex)
    x[0, :L] = np.eye(N).ravel()/N if start is None else start
    for count in range(1, 1501):
        previous = x[:, :L].copy()
        x[:, L:] = 0  # reset period integrals, retaining state and tangent
        for mat in mats:
            x = expm_multiply(mat, x.ravel()).reshape(x.shape)
        err = np.max(np.abs(x[:, :L]-previous))
        if err < 2e-14:
            break
    else:
        raise RuntimeError("Fixed point iteration did not converge")
    state = x[0, :L].reshape(N, N)
    assert abs(state.trace()-1) < 1e-10
    assert np.max(np.abs(state-state.conj().T)) < 1e-12
    assert np.linalg.eigvalsh(state).min() > 0
    if tangent:
        assert abs(x[1, :L].reshape(N, N).trace()) < 1e-10
    obs = x[:, L:]/(len(settings)*tau)
    assert np.max(np.abs(obs.imag)) < 1e-12
    assert np.max(np.abs(obs[:, 1]-A*obs[:, 0])) < 2e-11
    print(f"u={u:.6f}, periods={count}, fixed point residual {err:.2g}")
    return x[0, :L].copy(), obs.real


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    u, step = 1., 1e-4
    x, obs = periodic(u, tangent=True)
    p, pressure = obs[0]
    dp, slope = obs[1]
    # At imposed speed v the two directions sample u+v and u-v.
    plus = periodic(u+step, start=x)[1][0, 1]
    minus = periodic(u-step, start=x)[1][0, 1]
    check = (plus-minus)/(2*step)
    print("Wave numbers", k, "A", A)
    print("Mean upper population, derivative", p, dp)
    print("Mean one-direction pressure", pressure)
    print("Two-direction slope, tangent and direct differences", slope, check)
    assert abs(slope-check) < 2e-8
