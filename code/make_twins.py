"""List of twin-prime pairs (n, n+2) with n + 2 < X, X = 1e10 by default.

Segmented sieve of Eratosthenes on odd numbers (numpy). Output: the lower members n
as a sorted int64 array in data/twin_pairs_1e10.npy (27 412 679 pairs, about 220 MB).
This is the list read by d4_data.py.

Usage: python code/make_twins.py [X] [segment]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "data"))


def small_primes(m):
    s = np.ones(m + 1, dtype=bool)
    s[:2] = False
    for p in range(2, int(m ** 0.5) + 1):
        if s[p]:
            s[p * p::p] = False
    return np.flatnonzero(s)


def twins_below(X, seg=1 << 26):
    ps = small_primes(int(X ** 0.5) + 2)[1:]          # odd primes
    out = []
    lo = 0                                            # odd numbers lo+1, lo+3, ... (lo even)
    prev_last = None                                  # last prime of previous segment
    while lo < X:
        hi = min(lo + 2 * seg, X)                     # segment holds odd m with lo < m < hi
        n = (hi - lo) // 2
        s = np.ones(n, dtype=bool)                    # s[k] <-> m = lo + 1 + 2k
        for p in ps:
            if p * p >= hi:
                break
            st = max(p * p, ((lo + 1 + p - 1) // p) * p)
            if st % 2 == 0:
                st += p
            s[(st - lo - 1) // 2::p] = False
        if lo == 0:
            s[0] = False                              # 1 is not prime
        m = lo + 1 + 2 * np.flatnonzero(s)
        if prev_last is not None and m.size and m[0] - prev_last == 2:
            out.append(np.array([prev_last], dtype=np.int64))
        if m.size:
            d = np.flatnonzero(m[1:] - m[:-1] == 2)
            out.append(m[d].astype(np.int64))
            prev_last = m[-1]
        lo = hi
    return np.concatenate(out)


if __name__ == "__main__":
    X = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10 ** 10
    seg = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 26
    t0 = time.time()
    tw = twins_below(X, seg)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "twin_pairs_%.0e.npy" % X).replace("+", "")
    np.save(fn, tw)
    print(f"{tw.size} twin pairs (n, n+2) with n+2 < {X}; {fn}; {time.time() - t0:.0f} s")
