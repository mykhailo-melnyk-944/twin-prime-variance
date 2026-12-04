"""D4: Var/E of twin-pair counts in disjoint windows of length H, ranges [1e8,1e9], [1e9,1e10].

Pairs n with n, n+2 prime: data/twin_pairs_1e10.npy from make_twins.py (else n = t2 - 2 from data/figury).
E_j = c * S2 * int_{window} dt/ln^2 t (c fitted per range: sum N = sum E).
Var/E = sum (N_j - E_j)^2 / sum E_j * n/(n-1);  error: block bootstrap over consecutive windows.
Predictions pooled over windows (sum_j E_j V_j / sum_j E_j):
  (1) Cramer: 1; (2) 1 - theta^2/2, theta = ln H / ln x;
  (3) 1 + 2 rho Sigma(H), rho = E_j/H, Sigma exact (sigma.py);
  (4) D2 asymptotics: 1 - th'^2/2 - (2g-1+ln24pi) th'/L + 2 S2 c/L^2, th' = ln(H/6)/L.
"""
import os, sys, json
import numpy as np
from scipy.special import expi
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sigma import sigma, C2_EXACT

S2 = 2 * C2_EXACT
G = 0.5772156649015329
K1 = 2 * G - 1 + np.log(24 * np.pi)
CF = -3.0425276012573
FIG = os.path.normpath(os.path.join(HERE, "..", "data", "figury"))
OUT = os.path.normpath(os.path.join(HERE, "..", "data"))


TWINS = os.path.normpath(os.path.join(HERE, "..", "data", "twin_pairs_1e10.npy"))  # from make_twins.py


def load_pairs():
    if os.path.exists(TWINS):
        return np.load(TWINS)
    parts = []
    for lo in range(10):
        names = {0: "figs_0e00_1e09.npz", 9: "figs_9e09_1e10.npz"}
        fn = os.path.join(FIG, names.get(lo, f"figs_{lo}e09_{lo+1}e09.npz"))
        parts.append(np.load(fn)["t2"] - 2)
    n = np.unique(np.concatenate(parts))
    return n


def F(t):  # antiderivative of 1/ln^2 t
    return expi(np.log(t)) - t / np.log(t)


def analyse(n, lo, hi, H, Sig, rng, nboot=400):
    nw = int((hi - lo) // H)
    edges = lo + H * np.arange(nw + 1, dtype=np.float64)
    cnt = np.diff(np.searchsorted(n, edges.astype(np.int64), side="right")).astype(np.float64)
    E0 = S2 * (F(edges[1:]) - F(edges[:-1]))
    c = cnt.sum() / E0.sum()
    E = c * E0
    dev2 = (cnt - E) ** 2
    ratio = dev2.sum() / E.sum() * nw / (nw - 1)
    xm = 0.5 * (edges[1:] + edges[:-1]); L = np.log(xm)
    th = np.log(H) / L; thp = np.log(H / 6) / L
    preds = {
        "cramer": 1.0,
        "lead": np.sum(E * (1 - th**2 / 2)) / E.sum(),
        "full": np.sum(E * (1 + 2 * (E / H) * Sig)) / E.sum(),
        "D2": np.sum(E * (1 - thp**2 / 2 - K1 * thp / L + 2 * S2 * CF / L**2)) / E.sum(),
        # with the diagonal term -rho (sum p(1-p) = E(1-rho)), cf. Rios (2)
        "full_rho": np.sum(E * (1 - E / H + 2 * (E / H) * Sig)) / E.sum(),
        "D2_rho": np.sum(E * (1 - thp**2 / 2 - K1 * thp / L + S2 * (2 * CF - 1) / L**2)) / E.sum(),
    }
    # block bootstrap: ~40 blocks of consecutive windows
    nb = min(40, nw); bl = nw // nb
    bd = dev2[: nb * bl].reshape(nb, bl).sum(1); be = E[: nb * bl].reshape(nb, bl).sum(1)
    bs = []
    for _ in range(nboot):
        j = rng.integers(0, nb, nb)
        bs.append(bd[j].sum() / be[j].sum())
    err = float(np.std(bs)) * nw / (nw - 1)
    return dict(H=H, lo=lo, hi=hi, nwin=nw, c=c, meanN=cnt.mean(), ratio=ratio, err=err, **preds)


if __name__ == "__main__":
    n = load_pairs()
    print("pairs loaded:", len(n), n[:3], n[-1])
    Hs = [100, 300, 1000, 3000, 10**4, 3 * 10**4, 10**5, 3 * 10**5, 10**6, 3 * 10**6, 10**7]
    Sig = dict(zip(Hs, sigma(Hs)))
    rng = np.random.default_rng(12345)
    res = []
    for lo, hi in ((1e8, 1e9), (1e9, 1e10)):
        for H in Hs:
            r = analyse(n, lo, hi, H, Sig[H], rng)
            res.append(r)
            print(f"[{lo:.0e},{hi:.0e}] H={H:>8} nw={r['nwin']:>8} c={r['c']:.4f} Var/E={r['ratio']:.4f}±{r['err']:.4f} "
                  f"| lead {r['lead']:.4f} full {r['full']:.4f} full-rho {r['full_rho']:.4f} D2-rho {r['D2_rho']:.4f}", flush=True)
    with open(os.path.join(OUT, "d4_results.json"), "w") as f:
        json.dump(res, f, indent=1)
