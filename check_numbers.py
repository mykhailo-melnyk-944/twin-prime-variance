"""Recompute every number quoted in twin_variance_note.tex and check that the .tex contains it.

    python check_numbers.py > check_numbers.txt

Sources (read only): code/sigma.py (exact Sigma, constants),
data/sigma_seg_K166666667.txt (exact Sigma on H = 6K up to 1e9, iteration 4),
data/d4_results.json (Var/E on twin pairs up to 1e10, iteration 5),
Rios, Zenodo 24445291, Table 1 (H = 1e8 ... 1e11; typed in below from the PDF of [R]).
"""
import json, pathlib, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import mpmath as mp

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE
sys.path.insert(0, str(HERE / "code"))
from sigma import sigma, merdy_T, primes_upto, C_EXACT, C2_EXACT  # noqa: E402

DATA = ROOT / "data"
TEX = HERE / "twin_variance_note.tex"
mp.mp.dps = 30
fmtf = lambda x, spec: format(float(x), spec)
OUT = []          # (label, value-string that must occur in the tex)


def show(label, val, fmt, tex=None):
    s = fmtf(val, fmt)
    print(f"{label:58s} {s}")
    OUT.append((label, tex if tex is not None else s.replace("-", "-")))
    return val


# ---------------------------------------------------------------- 1. constants
print("== 1. Constants of the formal derivation (proofs/D2_vyvod.md)")
g, g1 = mp.euler, mp.stieltjes(1)
S2 = 2 * mp.mpf(C2_EXACT)
A = mp.mpf(C_EXACT)
Wf = lambda w: -mp.pi ** (-1 - w) * mp.gamma(w + 1) / (w - 1) * (mp.pi / 2) * mp.sinc(mp.pi * w / 2) / 2 ** w
W0, W1, W2 = (mp.diff(Wf, 0, k) for k in range(3))
Pm = 10 ** 7
p = primes_upto(Pm).astype(np.float64); p = p[p >= 5]
P2 = mp.mpf(float(np.sum(np.log(p) ** 2 / (p - 1) ** 2))) + mp.quad(lambda t: mp.log(t) / t ** 2, [Pm, mp.inf])
lnprod = mp.mpf(float(np.sum(np.log1p(-1.0 / (p - 2) ** 2)))) - mp.quad(lambda t: 1 / (t ** 2 * mp.log(t)), [Pm, mp.inf])
Pv = mp.exp(lnprod)                                    # prod_{p>=5} (1 - 1/(p-2)^2)
L1 = -g + 2 * g - W1 / W0 + 2 * mp.log(2) + mp.log(3)
L2 = (-2 * g1 - g ** 2) + 2 * (-2 * g1 - g ** 2) + (W2 / W0 - (W1 / W0) ** 2) \
     - 4 * mp.log(2) ** 2 - mp.mpf(3) / 2 * mp.log(3) ** 2 - 6 * P2
show("S2 = 2 C2", S2, ".7f")
show("A = prod_{p>=5}(1-4/(p-2)^2)", A, ".10f")
show("(log W)'(0) = 1-gamma-log 2pi", W1 / W0, ".7f")
show("check (log W)'(0) - (1-g-log2pi) [should be 0]", W1 / W0 - (1 - g - mp.log(2 * mp.pi)), ".1e", tex="")
show("(log W)''(0) - (1+pi^2/12) [should be 0]", W2 / W0 - (W1 / W0) ** 2 - (1 + mp.pi ** 2 / 12), ".1e", tex="")
show("L1 = 2gamma-1+log 24pi", L1, ".7f")
show("check L1 - (2g-1+log 24pi) [0]", L1 - (2 * g - 1 + mp.log(24 * mp.pi)), ".1e", tex="")
show("L2", L2, ".7f")
show("sum_{p>=5} log^2 p/(p-1)^2", P2, ".7f")
show("prod_{p>=5}(1-1/(p-2)^2)", Pv, ".7f")
show("gamma_1 (Stieltjes)", g1, ".7f")

b = -L1 / (2 * S2)
c_expl = mp.mpf(1) / 2 - (L1 ** 2 + L2) / (4 * S2) - mp.log(3) * Pv          # explicit formula in the note
kappa = 1 - (L2 + L1 ** 2) / (12 * S2) - mp.log(3) * Pv / 3                   # D2_vyvod §6
c_kappa = 3 * kappa - mp.mpf(5) / 2
print("\n== 2. b, c and Merdy's normalisation")
show("b = -(2g-1+log 24pi)/(2 S2)", b, ".7f")
show("c (explicit formula)", c_expl, ".7f")
show("c via kappa (D2 §6) - explicit [0]", c_kappa - c_expl, ".1e", tex="")
show("(L1^2+L2)/(4 S2)", (L1 ** 2 + L2) / (4 * S2), ".7f")
show("log 3 * prod", mp.log(3) * Pv, ".7f")
beta = b / 3
show("beta = b/3 = -(2g-1+log24pi)/(6 S2)", beta, ".7f")
show("kappa = (c+5/2)/3", kappa, ".7f")
L2B3 = (3 - 4 * S2) / (2 * S2 ** 2)
show("Merdy L2: -3/(2 S2^2)", -3 / (2 * S2 ** 2), ".7f")
show("Merdy B3: (3-2S2)/S2^2", (3 - 2 * S2) / S2 ** 2, ".7f")
show("Merdy L2+B3: (3-4S2)/(2S2^2)", L2B3, ".7f")
show("four-point part P+K4: b/3 - (3-4S2)/(2S2^2)", beta - L2B3, ".7f")
show("  ... same in units of b (times 3)", 3 * (beta - L2B3), ".4f")
show("leading coefficient in Merdy units -1/(12 S2)", -1 / (12 * S2), ".7f")
show("pairs: (1-g-log 2pi)/2 + 1/2 (MS constant)", (1 - g - mp.log(2 * mp.pi)) / 2 + mp.mpf(1) / 2, ".5f")
# normalisation check against Merdy [M2, Table 2]: B(H) on the lattice, weight 1-|i|/H
Tm = merdy_T([16666, 166666, 1666666], C_EXACT)
for H, v, ref in zip([16666, 166666, 1666666], Tm, [-11.648100, -16.109631, -21.232422]):
    show(f"B({H}) ours vs Merdy Table 2 {ref}: diff", v - ref, ".1e", tex="")
assert all(abs(v - r) < 2e-6 for v, r in zip(Tm, [-11.648100, -16.109631, -21.232422]))
# identity Sigma(6N) = 3B(N) - 5/2
Sg = sigma([6 * 16666, 6 * 166666], C=C_EXACT)
show("Sigma(6N) - (3B(N)-5/2), N=16666", Sg[0] - (3 * Tm[0] - 2.5), ".1e", tex="")
show("Sigma(6N) - (3B(N)-5/2), N=166666", Sg[1] - (3 * Tm[1] - 2.5), ".1e", tex="")

# ---------------------------------------------------------------- 3. residual table
print("\n== 3. Residual Sigma(H) - formula, nothing fitted")
bf, cf, S2f = float(b), float(c_expl), float(S2)
F = lambda H: -np.log(H / 6) ** 2 / (4 * S2f) + bf * np.log(H / 6) + cf
own = dict(zip([10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7], sigma([10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7], C=C_EXACT)))
seg = np.loadtxt(DATA / "sigma_seg_K166666667.txt", comments="#")
segd = dict(zip(seg[:, 0].astype(np.int64), seg[:, 1]))
own[99999996] = segd[99999996]; own[999999996] = segd[999999996]
RIOS = {10 ** 8: -145.730, 10 ** 9: -179.561, 10 ** 10: -216.893, 10 ** 11: -257.727}   # D = S2^2 Sigma
for H, v in own.items():
    show(f"own   H={H:>11d}  Sigma={v:.5f}  residual", v - F(H), "+.4f")
for H, D in RIOS.items():
    v = D / S2f ** 2
    show(f"Rios  H=1e{int(np.log10(H)):<2d}        Sigma={v:.4f}  residual", v - F(H), "+.4f")
show("Rios precision: 5e-4 in D -> in Sigma", 5e-4 / S2f ** 2, ".1e")

# free fit on 1e7..1e9 (leading coefficient fixed), point bootstrap
H = seg[:, 0]; S = seg[:, 1]
m = (H >= 1e7) & (H <= 1.0000001e9)
l = np.log(H[m] / 6); y = S[m] + l ** 2 / (4 * S2f)
X = np.vstack([l, np.ones_like(l)]).T
coef = np.linalg.lstsq(X, y, rcond=None)[0]
rng = np.random.default_rng(1)
bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in (rng.integers(0, len(l), len(l)) for _ in range(400))])
show("free fit 1e7-1e9: b", coef[0], ".4f")
show("  +- (bootstrap)", bs[:, 0].std(), ".4f")
show("free fit 1e7-1e9: c", coef[1], ".3f")
show("  +- (bootstrap)", bs[:, 1].std(), ".3f")
# log H log log H term: fit x*L log L + y*L + z to Sigma + lead on H >= 1e5
m5 = H >= 1e5
Lh = np.log(H[m5]); y5 = S[m5] + np.log(H[m5] / 6) ** 2 / (4 * S2f)
x5 = np.linalg.lstsq(np.vstack([Lh * np.log(Lh), Lh, np.ones_like(Lh)]).T, y5, rcond=None)[0]
show("free fit x*L logL + y*L + z on H>=1e5: x", x5[0], "+.3f")
m6 = (H >= 1e6) & (H <= 1.0000001e9)
res6 = np.abs(S[m6] - F(H[m6])).max()
dLL = np.log(1e9) * np.log(np.log(1e9)) - np.log(1e6) * np.log(np.log(1e6))
show("max |residual| on 1e6..1e9 (dense grid)", res6, ".3f")
show("change of L log L on 1e6..1e9", dLL, ".1f")
show("=> |x| <~ max|res|/change", res6 / dLL, ".1e")
for lo, hi in [(1e7, 1e8), (1e8, 1.0000001e9)]:
    mm = (H >= lo) & (H < hi)
    show(f"max |residual| dense grid on [{lo:.0e},{hi:.0e})", np.abs(S[mm] - F(H[mm])).max(), ".4f")

# ---------------------------------------------------------------- 3b. quotations from the sources
print("\n== 3b. Quotations used in the note: present verbatim in data/lit/ (whitespace normalised)")
LIT = DATA / "lit"
import re
norm = lambda s: " ".join(re.sub(r"[\ue000-\uf8ff\x00-\x08\x0b-\x1f]", " ", s).split())   # drop PDF glyphs and control chars
SRC = {} if not LIT.exists() else {f: norm((LIT / f).read_text(encoding="utf8", errors="ignore")) for f in
       ("rios.txt", "mc.txt", "merdy_v1.tex", "merdy_v2.tex", "ms_a.txt")}
QUOTES = [
    ("rios.txt", "Fixing the leading coeﬃcient of the twin sum at its conjectured value and ﬁtting the rest on 104 ≤H ≤1010"),
    ("rios.txt", "D(0,2)(H) = −S 4 log2 H −1.776 log H −1.00 (rms residual 0.05)"),
    ("rios.txt", "For the intervals [n2, (n + 1)2) this reads (3) V ≈1 − 1 8 log2(2n) + 0.673 log(2n) + 0.710 log2 n"),
    ("rios.txt", "on 26 stretches of 1000 consecutive n near n = 106 we measured V = 0.806 ± 0.007 against 0.807"),
    ("rios.txt", "VB(x, H) = 1 −SB Lk + 2 DB(H) SB Lk"),
    ("rios.txt", "where DB is taken with fB(h) = 0 for h ∈B −B"),
    ("rios.txt", "Remark 1. A proof would need: (a) control of the range H/(log H)A < q < H(log H)A"),
    ("rios.txt", "grows like log H for twin pairs (1.35 →2.8 between 104 and 107)"),
    ("mc.txt", "wH(i) = max(1 −|i|/H, 0)"),
    ("mc.txt", "B(H) = X 0<|i|<H wH(i) g(i) −1 . (1)"),
    ("mc.txt", "B(H) = L2(H) + B3(H) + P(H) + K4(H), (7)"),
    ("mc.txt", "= −0.6543206 . . . log H +O"),
    ("mc.txt", "of log H in P + K4 is not determined"),
    ("merdy_v2.tex", "noted that an asymptotic with a secondary term would require a Montgomery--Soundararajan-type "
                     "evaluation of the transition range of moduli $q\\asymp H$, which he had not carried out"),
    ("merdy_v2.tex", "where Jackson also compared the prediction with twin-prime counts up to $10^{13}$"),
]
if not LIT.exists():
    print("  skipped: the cited papers are not included in this repository (copyright);"
          " put rios.txt, mc.txt, merdy_v1.tex, merdy_v2.tex, ms_a.txt into data/lit/ to run this check")
for f, q in (QUOTES if LIT.exists() else []):
    ok = norm(q) in SRC[f]
    print(f"  {'OK ' if ok else 'NOT FOUND'} {f:13s} {q[:90]}")
    assert ok, (f, q)
# Merdy's B in [M2] is the same object as in [M1] and in our identity: Table 2 of [M2] = column B(H)
print("  [M2] B(H) (eq. (1)) is the sum to which L2+B3 = (3-4S2)/(2S2^2) log H refers (eq. (7), (42)):"
      " same lattice 6i, weight max(1-|i|/H,0); numerically identical to ours (section 2).")

# ---------------------------------------------------------------- 3c. Rios, formula (3)
print("\n== 3c. Comparison with the empirical formula (3) of Rios (windows [n^2,(n+1)^2))")
# Rios: V = 1 - S/L^2 + 2 D(H)/(S L^2), D = S^2 Sigma (his (2), k=2, overlap term 0 since {0,2,4} inadmissible)
# windows [n^2,(n+1)^2): x = n^2, L = 2 ln n, H = 2n+1.  Ours: V = 1 - rho + 2 rho Sigma, rho = S/L^2 -> identical.
# With Sigma = -(ln H')^2/(4S) + b ln H' + c:  V = 1 - [ (ln H')^2/8 + (L1/4) ln H' + S(1-2c)/4 ] / ln^2 n.
l2_, l3_, l6_ = mp.log(2), mp.log(3), mp.log(6)
num_c = S2 * (1 - 2 * c_expl) / 4
our_lnn = (mp.mpf(1) / 8, L1 / 4 - l3_ / 4, l3_ ** 2 / 8 - L1 * l3_ / 4 + num_c)        # H' = n/3
our_ln2n = (mp.mpf(1) / 8, L1 / 4 - l6_ / 4, l6_ ** 2 / 8 - L1 * l6_ / 4 + num_c)       # H' = 2n/6
rios_ln2n = (mp.mpf(1) / 8, mp.mpf("0.673"), mp.mpf("0.710"))
rios_lnn = (mp.mpf(1) / 8, rios_ln2n[1] + l2_ / 4, rios_ln2n[2] + rios_ln2n[1] * l2_ + l2_ ** 2 / 8)
show("numerator constant S2(1-2c)/4", num_c, ".4f")
show("ours,  ln(2n) form: coefficient of ln(2n)", our_ln2n[1], ".3f")
show("Rios (3), ln(2n) form: coefficient of ln(2n)", rios_ln2n[1], ".3f")
show("ours,  ln(2n) form: constant", our_ln2n[2], ".3f")
show("Rios (3), ln(2n) form: constant", rios_ln2n[2], ".3f")
show("ours,  ln n form: coefficient of ln n = (L1 - ln 3)/4", our_lnn[1], ".3f")
show("Rios (3), ln n form: 0.673 + ln2/4", rios_lnn[1], ".3f")
show("ours,  ln n form: constant", our_lnn[2], ".3f")
show("Rios (3), ln n form: 0.710 + 0.673 ln2 + ln^2 2/8", rios_lnn[2], ".3f")
# Rios's fit of D(H) itself, in ln H: D = S^2 Sigma
show("ours: D = S2^2 Sigma, coefficient of ln H", S2 * l6_ / 2 + S2 ** 2 * b, ".3f")
show("ours: D, constant", S2 ** 2 * (-l6_ ** 2 / (4 * S2) - b * l6_ + c_expl), ".3f")
dDconst = -1.00 - S2 ** 2 * (-l6_ ** 2 / (4 * S2) - b * l6_ + c_expl)
show("Rios D constant (-1.00) - ours", dDconst, ".3f")
Vf = lambda n, co, two: 1 - (co[0] * mp.log((2 if two else 1) * n) ** 2 + co[1] * mp.log((2 if two else 1) * n) + co[2]) / mp.log(n) ** 2
n6 = 10 ** 6
Sx = sigma([2 * n6 + 1], C=C_EXACT)[0]
rho6 = S2f / (4 * np.log(n6) ** 2)
show("n=1e6: Sigma(2n+1) exact", Sx, ".4f")
show("n=1e6: V, (2.1) with exact Sigma(2n+1)", 1 - rho6 + 2 * rho6 * Sx, ".4f")
Hp6 = mp.log(mp.mpf(2 * n6 + 1) / 6)
show("n=1e6: V, our asymptotics (H = 2n+1)", 1 - (Hp6 ** 2 / 8 + L1 / 4 * Hp6 + num_c) / mp.log(n6) ** 2, ".4f")
show("n=1e6: V, Rios (3)", Vf(n6, rios_ln2n, True), ".4f")
show("n=1e6: ours (asympt.) - Rios (3)", 1 - (Hp6 ** 2 / 8 + L1 / 4 * Hp6 + num_c) / mp.log(n6) ** 2 - Vf(n6, rios_ln2n, True), "+.1e")
dV = max(abs(Vf(n, our_ln2n, True) - Vf(n, rios_ln2n, True)) for n in np.logspace(2, 8, 61))
show("max |ours - Rios (3)| for 1e2 <= n <= 1e8", dV, ".1e")
show("Rios measured at n~1e6 (x~1e12)", 0.806, ".3f")

# ---------------------------------------------------------------- 4. Var/E
print("\n== 4. Var/E on twin pairs up to 1e10 (data/d4_results.json)")
d4 = json.load(open(DATA / "d4_results.json"))
print(f"{'range':14s} {'H':>9s} {'data':>8s} {'err':>7s} {'1-th^2/2':>9s} {'(1)':>8s} {'asympt':>8s}")
chi = {}
for r in d4:
    rng_ = f"[{r['lo']:.0e},{r['hi']:.0e}]"
    print(f"{rng_:14s} {r['H']:9d} {r['ratio']:8.4f} {r['err']:7.4f} {r['lead']:9.3f} {r['full_rho']:8.4f} {r['D2_rho']:8.4f}")
    for k in ("lead", "full_rho", "full", "D2_rho"):
        chi.setdefault((r['lo'], k), []).append(((r['ratio'] - r[k]) / r['err']) ** 2)
for (lo, k), v in sorted(chi.items()):
    print(f"chi2  lo={lo:.0e}  {k:9s} n={len(v):2d}  chi2={sum(v):10.1f}")
show("chi2 of (1) on [1e8,1e9]", sum(chi[(1e8, 'full_rho')]), ".1f")
show("chi2 of (1) on [1e9,1e10]", sum(chi[(1e9, 'full_rho')]), ".1f")
show("max |z| of (1)", max(max(np.sqrt(chi[(lo, 'full_rho')])) for lo in (1e8, 1e9)), ".1f")
show("density factor on [1e8,1e9]", [r for r in d4 if r['lo'] == 1e8][0]['c'], ".4f")
show("density factor on [1e9,1e10]", [r for r in d4 if r['lo'] == 1e9][0]['c'], ".4f")
r100 = [r for r in d4 if r['lo'] == 1e9 and r['H'] == 100][0]
show("H=100 [1e9,1e10]: z without -rho", (r100['ratio'] - r100['full']) / r100['err'], "+.1f")
show("H=100 [1e9,1e10]: z with -rho", (r100['ratio'] - r100['full_rho']) / r100['err'], "+.1f")
show("2gamma - 1 + log 24pi", L1, ".4f")

# ---------------------------------------------------------------- 4b. agreement with the loop records
print("\n== 4b. Agreement with the computation log of iterations 4 and 5 (as printed there)")
IT5 = {(1e8, 100): (0.9395, 0.9401, 0.9347), (1e8, 1000): (0.8865, 0.8867, 0.8857), (1e8, 10000): (0.8210, 0.8236, 0.8233),
       (1e9, 100): (0.9513, 0.9519, 0.9475), (1e9, 1000): (0.9092, 0.9090, 0.9082), (1e9, 10000): (0.8600, 0.8583, 0.8581)}
for (lo, Hh), vals in IT5.items():
    r = [r for r in d4 if r['lo'] == lo and r['H'] == Hh][0]
    ok = all(abs(r[k] - v) < 6e-5 for k, v in zip(("ratio", "full_rho", "D2_rho"), vals))
    print(f"  {'OK ' if ok else 'DIFF'} iter_005 lo={lo:.0e} H={Hh}: {vals}"); assert ok
# iter_004 quotes the residual at the points of the logarithmic grid nearest to 6*10^k
IT4 = {5946: 0.110, 61698: 0.055, 589020: -0.034, 6113184: 0.002, 63446400: 0.002}
for Hh, v in IT4.items():
    rr = segd[Hh] - F(Hh)
    ok = abs(rr - v) < 6e-4
    print(f"  {'OK ' if ok else 'DIFF'} iter_004 residual H={Hh}: printed {v:+.3f}, recomputed {rr:+.4f}"); assert ok
print("  iter_005 printed z at H=100 as -6.4 sigma / -1.2 sigma with the error rounded to 0.0005;"
      " with the unrounded bootstrap error: see section 4 (the note uses the unrounded values).")

# ---------------------------------------------------------------- 5. the tex contains these numbers
print("\n== 5. Numbers required in twin_variance_note.tex")
if TEX.exists():
    tex = TEX.read_text(encoding="utf8").replace("{,}", "").replace("\\,", "")
    need = {
        "b": fmtf(b, ".7f"), "c": fmtf(c_expl, ".7f"), "beta": fmtf(beta, ".7f"),
        "kappa": fmtf(kappa, ".7f"), "L2B3": fmtf(L2B3, ".7f"), "fourpt": fmtf(beta - L2B3, ".7f"),
        "L1": fmtf(L1, ".7f"), "L2": fmtf(L2, ".7f"), "P2": fmtf(P2, ".7f"), "Pv": fmtf(Pv, ".7f"),
        "MSconst": fmtf((1 - g - mp.log(2 * mp.pi)) / 2 + mp.mpf(1) / 2, ".5f"),
        "fit_b": fmtf(coef[0], ".4f"), "fit_c": fmtf(coef[1], ".3f"),
        "chi1": fmtf(sum(chi[(1e8, 'full_rho')]), ".1f"), "chi2": fmtf(sum(chi[(1e9, 'full_rho')]), ".1f"),
        "S2": fmtf(S2, ".7f"), "C": fmtf(A, ".10f"),
        "(L1^2+L2)/4S2": fmtf((L1 ** 2 + L2) / (4 * S2), ".7f"), "log3*prod": fmtf(mp.log(3) * Pv, ".7f"),
        "C*Ev(0)": fmtf(Pv / 3, ".7f"), "L1 short": fmtf(L1, ".4f"),
        "fit_b err": fmtf(bs[:, 0].std(), ".4f"), "fit_c err": fmtf(bs[:, 1].std(), ".3f"),
        "x loglog": fmtf(x5[0], ".3f"), "max res 1e6-1e9": fmtf(res6, ".3f"), "dLlogL": fmtf(dLL, ".1f"),
        "|x| bound": "1.1\\cdot10^{-3}",   # value asserted below
        "dense 1e7-1e8": fmtf(np.abs(S[(H >= 1e7) & (H < 1e8)] - F(H[(H >= 1e7) & (H < 1e8)])).max(), ".4f"),
        "dense 1e8-1e9": fmtf(np.abs(S[H >= 1e8] - F(H[H >= 1e8])).max(), ".4f"),
        "maxz": fmtf(max(max(np.sqrt(chi[(lo, 'full_rho')])) for lo in (1e8, 1e9)), ".1f"),
        "z no rho": fmtf(abs((r100['ratio'] - r100['full']) / r100['err']), ".1f") + "\\sigma",
        "z rho": fmtf(abs((r100['ratio'] - r100['full_rho']) / r100['err']), ".1f") + "\\sigma",
        "dens1": fmtf([r for r in d4 if r['lo'] == 1e8][0]['c'], ".4f"),
        "dens2": fmtf([r for r in d4 if r['lo'] == 1e9][0]['c'], ".4f"),
        "Rios rounding": "2.9\\cdot10^{-4}", "Merdy T2 diff < 5e-7": "5\\cdot10^{-7}",
        # v1: comparison with Rios (3), section 3c
        "num const": fmtf(num_c, ".4f"),
        "ours ln2n coef": "& $" + fmtf(our_ln2n[1], ".3f") + "$ & $" + fmtf(rios_ln2n[1], ".3f") + "$",
        "ours ln2n const": "& $" + fmtf(our_ln2n[2], ".3f") + "$ & $" + fmtf(rios_ln2n[2], ".3f") + "$",
        "ours lnn coef": "& $" + fmtf(our_lnn[1], ".3f") + "$ & $" + fmtf(rios_lnn[1], ".3f") + "$",
        "ours lnn const": "& $" + fmtf(our_lnn[2], ".3f") + "$ & $" + fmtf(rios_lnn[2], ".3f") + "$",
        "D coef": "& $" + fmtf(S2 * l6_ / 2 + S2 ** 2 * b, ".3f") + "$ & $-1.776$",
        "D const": "& $" + fmtf(S2 ** 2 * (-l6_ ** 2 / (4 * S2) - b * l6_ + c_expl), ".3f") + "$ & $-1.00$",
        "D const diff": "by $" + fmtf(dDconst, ".3f") + "$ in $D$",
        "V(1e6)": "$V=" + fmtf(1 - (Hp6 ** 2 / 8 + L1 / 4 * Hp6 + num_c) / mp.log(n6) ** 2, ".4f") + "$",
        "V(1e6): exact = asympt = Rios (3)": (fmtf(1 - rho6 + 2 * rho6 * Sx, ".4f") if fmtf(1 - rho6 + 2 * rho6 * Sx, ".4f")
                                             == fmtf(Vf(n6, rios_ln2n, True), ".4f") else "MISMATCH"),
        "V diff 1e6": fmtf(abs(1 - (Hp6 ** 2 / 8 + L1 / 4 * Hp6 + num_c) / mp.log(n6) ** 2 - Vf(n6, rios_ln2n, True)) / 1e-6, ".1f") + "\\cdot10^{-6}",
        "max V diff": fmtf(dV / 1e-4, ".1f") + "\\cdot10^{-4}",
        "Rios measured": "$V=0.806\\pm0.007$",
    }
    assert abs(res6 / dLL - 1.1e-3) < 0.05e-3 and 5e-4 / S2f ** 2 < 2.95e-4 and max(abs(v - r) for v, r in zip(Tm, [-11.648100, -16.109631, -21.232422])) < 5e-7
    rows = []   # expected table rows, in order of appearance: list of numbers that must be on that line
    for H in [10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8, 10 ** 9, 10 ** 10, 10 ** 11]:
        Hown = {10 ** 8: 99999996, 10 ** 9: 999999996}.get(H, H)
        r = []
        if Hown in own:
            r += [fmtf(own[Hown], ".5f"), fmtf(own[Hown] - F(Hown), "+.4f")]
        if H in RIOS:
            r += [fmtf(RIOS[H] / S2f ** 2 - F(H), "+.4f")]
        rows.append((f"residual H=1e{int(np.log10(H))}", r))
    for lo in (1e8, 1e9):
        for r in sorted((r for r in d4 if r['lo'] == lo), key=lambda r: r['H']):
            if r['H'] in (10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
                rows.append((f"Var/E lo={lo:.0e} H={r['H']}",
                             [fmtf(r[k], ".4f") for k in ("ratio", "err", "lead", "full_rho", "D2_rho")]))
    lines = [s for s in tex.splitlines() if s.lstrip().startswith("$10^{") and "&" in s]
    print(f"  table rows in tex: {len(lines)}, expected {len(rows)}")
    badrows = 0
    for (name, nums), line in zip(rows, lines):
        miss = [x for x in nums if x not in line and x.replace("+", "") not in line]
        badrows += bool(miss)
        print(f"  {'OK ' if not miss else 'BAD'} {name:28s} {' '.join(nums)}" + (f"   missing {miss}" if miss else ""))
    if len(lines) != len(rows):
        badrows += 1
    bad = 0
    for k, s in need.items():
        s_tex = s.replace("-", "-")
        ok = s_tex in tex or s_tex.replace("+", "") in tex
        bad += not ok
        print(f"  {'OK ' if ok else 'MISSING'} {k:22s} {s}")
    print("ALL NUMBERS AND TABLE ROWS FOUND IN TEX" if not (bad or badrows) else f"PROBLEMS: {bad} number(s), {badrows} row(s)")

    # ------------------------------------------------------------ 6. the Russian version (decimal commas)
    TEX_RU = HERE / "twin_variance_note_ru.tex"
    print("\n== 6. Numbers required in twin_variance_note_ru.tex (decimal comma read as point)")
    if TEX_RU.exists():
        ru = re.sub(r"(\d),(\d)", r"\1.\2", TEX_RU.read_text(encoding="utf8").replace("\\,", ""))
        lines_ru = [s for s in ru.splitlines() if s.lstrip().startswith("$10^{") and "&" in s]
        badru = int(len(lines_ru) != len(rows))
        for (name, nums), line in zip(rows, lines_ru):
            miss = [x for x in nums if x not in line and x.replace("+", "") not in line]
            badru += bool(miss)
            if miss:
                print(f"  BAD {name}: missing {miss}")
        skip = {"D const diff"}          # English phrase; the number itself is checked below
        for k, s in need.items():
            if k in skip:
                continue
            if not (s in ru or s.replace("+", "") in ru):
                badru += 1; print(f"  MISSING {k:22s} {s}")
        if not ("$" + fmtf(dDconst, ".3f") + "$ в $D$") in ru:
            badru += 1; print("  MISSING D const diff (ru)")
        print(f"  table rows: {len(lines_ru)}, expected {len(rows)}")
        print("RU: ALL NUMBERS AND TABLE ROWS FOUND" if not badru else f"RU: PROBLEMS: {badru}")
    else:
        print("  Russian version not included here")
else:
    print("tex not written yet")
