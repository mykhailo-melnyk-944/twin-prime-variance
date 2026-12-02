"""Segmented exact Sigma(H), H = 6K up to 6*Kmax, with resumable progress.

Sigma(6K) = sum_{k<=K} (1 - k/K) d_k - 5/2,   d_k = r(6k) - 6,
r(6k) = 6C * Af(6k) * Bf(6k-2) * Bf(6k+2),  Af(n) = prod_{p|n,p>=5} (p-2)/(p-4),  Bf(n) = prod (p-3)/(p-4).
Accumulate D0(K) = sum d_k, D1(K) = sum k d_k  ->  Sigma(6K) = D0 - D1/K - 5/2.
Usage: python sigma_seg.py Kmax [block] [time_limit_s]
"""
import sys, os, time, math
import numpy as np
from sigma import primes_upto, C_EXACT

OUT = os.path.join(os.path.dirname(__file__), "..", "data")


def checkpoints(Kmax):
    ks = set(np.unique(np.round(np.logspace(1, math.log10(Kmax), 200)).astype(np.int64)).tolist())
    for e in range(2, 12):
        for m in (1, 2, 5):
            H = m * 10**e
            if H // 6 <= Kmax:
                ks.add(H // 6)  # H' = 6*(H//6), nearest multiple of 6 below
    ks.add(Kmax)
    return np.array(sorted(ks), dtype=np.int64)


def block(k0, k1, P):
    """d_k for k in [k0,k1)."""
    k = np.arange(k0, k1, dtype=np.int64)
    fac = np.ones(k1 - k0)
    for sh, kind in ((0, "A"), (-2, "B"), (2, "B")):
        n = 6 * k + sh
        rem = n.copy()
        f = np.ones(k1 - k0)
        for p in P:
            p = int(p)
            # residue of k with p | 6k+sh
            if p == 2:
                rem //= (rem & -rem)  # strip all factors of 2
                continue
            if p == 3:
                m = rem % 3 == 0
                while m.any():
                    rem[m] //= 3
                    m = rem % 3 == 0
                continue
            inv6 = pow(6, -1, p)
            t = (-sh * inv6) % p
            st = (t - k0) % p
            if st < len(k):
                f[st::p] *= (p - 2) / (p - 4) if kind == "A" else (p - 3) / (p - 4)
            pj = p
            while pj <= n[-1]:
                t = (-sh * pow(6, -1, pj)) % pj
                st = (t - k0) % pj
                if st < len(k):
                    rem[st::pj] //= p
                pj *= p
        big = rem > 1  # remaining cofactor is a prime > sqrt(n_max)
        q = rem[big].astype(np.float64)
        f[big] *= (q - 2) / (q - 4) if kind == "A" else (q - 3) / (q - 4)
        fac *= f
    return 6 * C_EXACT * fac - 6.0


def run(Kmax, B=5 * 10**6, tlimit=1500):
    os.makedirs(OUT, exist_ok=True)
    state = os.path.join(OUT, f"seg_state_K{Kmax}.npz")
    cps = checkpoints(Kmax)
    if os.path.exists(state):
        z = np.load(state)
        k0, D0, D1 = int(z["k0"]), float(z["D0"]), float(z["D1"])
        res = dict(zip(z["cpk"].tolist(), z["cpv"].tolist()))
    else:
        k0, D0, D1, res = 1, 0.0, 0.0, {}
    P = primes_upto(int(math.isqrt(6 * Kmax + 2)) + 1)
    t0 = time.time()
    while k0 <= Kmax and time.time() - t0 < tlimit:
        k1 = min(k0 + B, Kmax + 1)
        d = block(k0, k1, P)
        kk = np.arange(k0, k1, dtype=np.float64)
        c0 = D0 + np.cumsum(d)
        c1 = D1 + np.cumsum(kk * d)
        sel = cps[(cps >= k0) & (cps < k1)]
        for K in sel:
            i = K - k0
            res[int(K)] = c0[i] - c1[i] / K - 2.5
        D0 = float(D0 + math.fsum(d)); D1 = float(D1 + math.fsum(kk * d))
        k0 = k1
        np.savez(state, k0=k0, D0=D0, D1=D1, cpk=np.array(list(res.keys())), cpv=np.array(list(res.values())))
        print(f"k0={k0:.3e}  {time.time()-t0:.0f}s", flush=True)
    done = k0 > Kmax
    if done:
        ks = sorted(res)
        np.savetxt(os.path.join(OUT, f"sigma_seg_K{Kmax}.txt"), np.c_[6 * np.array(ks), [res[k] for k in ks]],
                   fmt=["%d", "%.10f"], header="H=6K  Sigma(H)  (segmented exact, C prime-zeta)")
    return done, res


if __name__ == "__main__":
    Kmax = int(float(sys.argv[1]))
    B = int(float(sys.argv[2])) if len(sys.argv) > 2 else 5 * 10**6
    tl = float(sys.argv[3]) if len(sys.argv) > 3 else 1500
    done, res = run(Kmax, B, tl)
    print("DONE" if done else "PARTIAL", len(res))
