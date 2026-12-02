"""Sigma(H) = sum_{h=1}^{H} (1 - h/H) (r(h) - 1),  r(h) = S({0,2,h,h+2}) / S_2^2.

Exact factorisation (no truncation in h):
  generic local factor at q>=5 (nu=4):  q(q-4)/(q-2)^2 = 1 - 4/(q-2)^2
  r(h) = 6 C * prod_{q|h, q>=5} (q-2)/(q-4) * prod_{q|(h-2)(h+2), q>=5} (q-3)/(q-4),   6 | h
  C = prod_{q>=5} (1 - 4/(q-2)^2)  (only C needs a prime cutoff Q; tail ~ -4/(Q ln Q) in log).
Pairs {0,h}:  s(h) = S({0,h})/S_2 ... normalised mean 1:
  s(h) = 2 C2 prod_{p|h, p>2} (p-1)/(p-2) for even h, 0 for odd; C2 = prod_{p>2} (1 - 1/(p-1)^2).
"""
import numpy as np


def primes_upto(n):
    s = np.ones(n + 1, dtype=bool)
    s[:2] = False
    s[4::2] = False
    for p in range(3, int(n ** 0.5) + 1, 2):
        if s[p]:
            s[p * p::2 * p] = False
    return np.nonzero(s)[0]


# high-precision values (mpmath, prime zeta; see iter_001.md):
#   ln C  = sum_{q>=5} [ln(1-4/q) - 2 ln(1-2/q)],  ln C2 = sum_{p>=3} [ln(1-2/p) - 2 ln(1-1/p)]
C_EXACT = 0.396880363836133399499962263475
C2_EXACT = 1.32032363169373914785562422003 / 2


def euler_constants(Q=None):
    """Return (C, C2). Q=None: exact (prime-zeta) values; else primes <= Q plus tail E1(ln Q)."""
    if Q is None:
        return C_EXACT, C2_EXACT
    from scipy.special import exp1
    P = primes_upto(Q).astype(np.float64)
    tail = float(exp1(np.log(Q)))  # sum_{q>Q} q^-2 ~ int_Q^inf dt/(t^2 ln t)
    q5 = P[P >= 5]
    lnC = np.sum(np.log1p(-4.0 / (q5 - 2) ** 2)) - 4 * tail
    p3 = P[P >= 3]
    lnC2 = np.sum(np.log1p(-1.0 / (p3 - 1) ** 2)) - tail
    return float(np.exp(lnC)), float(np.exp(lnC2))


def _mult_arrays(N, fa, fb=None, pmin=5):
    """A[n] = prod_{q|n, q>=pmin} fa(q); optionally B likewise with fb."""
    A = np.ones(N + 1)
    B = np.ones(N + 1) if fb is not None else None
    for q in primes_upto(N):
        if q < pmin:
            continue
        A[q::q] *= fa(q)
        if B is not None:
            B[q::q] *= fb(q)
    return A, B


def r_values(Hmax, C):
    """r(h) for h = 1..Hmax (index h-1)."""
    N = Hmax + 2
    A, B = _mult_arrays(N, lambda q: (q - 2) / (q - 4), lambda q: (q - 3) / (q - 4))
    r = np.zeros(Hmax)
    h = np.arange(6, Hmax + 1, 6)
    r[h - 1] = 6 * C * A[h] * B[h - 2] * B[h + 2]
    return r


def pair_values(Hmax, C2):
    A, _ = _mult_arrays(Hmax, lambda p: (p - 1) / (p - 2), pmin=3)
    s = np.zeros(Hmax)
    h = np.arange(2, Hmax + 1, 2)
    s[h - 1] = 2 * C2 * A[h]
    return s


def cesaro(vals, Hs):
    """sum_{h<=H} (1-h/H)(vals(h)-1) for each H in Hs (vals indexed h-1)."""
    d = vals - 1.0
    h = np.arange(1, len(vals) + 1, dtype=np.float64)
    S0 = np.cumsum(d)
    S1 = np.cumsum(h * d)
    Hs = np.asarray(Hs, dtype=np.int64)
    return S0[Hs - 1] - S1[Hs - 1] / Hs


def sigma(Hs, Q=None, C=None):
    if C is None:
        C, _ = euler_constants(Q)
    return cesaro(r_values(int(max(Hs)), C), Hs)


def sigma_pairs(Hs, Q=None):
    _, C2 = euler_constants(Q)
    return cesaro(pair_values(int(max(Hs)), C2), Hs)


def merdy_T(Ns, C):
    """T(N) = sum_{0<|i|<N} (1-|i|/N)(g(i)-1), g(i) = r(6i)/6."""
    Nmax = int(max(Ns))
    r = r_values(6 * Nmax, C)
    g = r[6 * np.arange(1, Nmax + 1) - 1] / 6
    return 2 * cesaro(g, Ns)


if __name__ == "__main__":
    import sys, time, json
    t = time.time()
    Hs = [10**k for k in range(3, 8)]
    C, C2 = euler_constants()
    S = sigma(Hs, C=C)
    out = {"C": C, "S2": 2 * C2, "Sigma": dict(zip(map(str, Hs), S.tolist()))}
    print(json.dumps(out, indent=1), f"{time.time()-t:.1f}s")
