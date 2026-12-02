"""English figures for twin_variance_note.tex (data read only from data/).

    python make_figs.py   ->  img/var_over_E.pdf, img/sigma_residual.pdf
"""
import json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE / "code"))
from sigma import C2_EXACT  # noqa: E402

S2 = 2 * C2_EXACT
b, c = -1.6954991, -3.0425276          # checked in check_numbers.py
(HERE / "img").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "cm"})
INK, BLUE, ORANGE, GREEN = "#222222", "#2a6fdb", "#e07b39", "#1b9e77"

# ---- Fig. 1: Var/E
d4 = json.load(open(DATA / "d4_results.json"))
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
for ax, lo, title in zip(axs, (1e8, 1e9), (r"$x\in[10^8,10^9]$", r"$x\in[10^9,10^{10}]$")):
    rs = sorted((r for r in d4 if r["lo"] == lo), key=lambda r: r["H"])
    lH = np.log([r["H"] for r in rs])
    ax.axhline(1, color="#999999", lw=0.8, ls=":", label="Cramér model: 1")
    ax.plot(lH, [r["lead"] for r in rs], color=BLUE, lw=1.4, label=r"$1-\theta^2/2$")
    ax.plot(lH, [r["full_rho"] for r in rs], color=ORANGE, lw=1.4, label=r"(2.1) with exact $\Sigma(H)$")
    ax.plot(lH, [r["D2_rho"] for r in rs], color=GREEN, lw=1.2, ls="--", label="asymptotics (6.1)")
    ax.errorbar(lH, [r["ratio"] for r in rs], yerr=[r["err"] for r in rs], fmt="o", ms=3.2, mfc="white",
                mec=INK, ecolor=INK, elinewidth=0.9, capsize=1.8, label="twin pairs")
    ax.set_title(title, fontsize=9); ax.set_xlabel(r"$\log H$"); ax.grid(alpha=0.25, lw=0.5)
axs[0].set_ylabel(r"$\mathrm{Var}\,N/\mathbb{E}\,N$")
axs[1].legend(fontsize=7, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(HERE / "img" / "var_over_E.pdf"); fig.savefig(HERE / "img" / "var_over_E.png", dpi=200)

# ---- Fig. 2: residual of Sigma
seg = np.loadtxt(DATA / "sigma_seg_K166666667.txt", comments="#")
H, S = seg[:, 0], seg[:, 1]
m = H >= 1e3
F = lambda H: -np.log(H / 6) ** 2 / (4 * S2) + b * np.log(H / 6) + c
fig, ax = plt.subplots(figsize=(6.4, 2.2))
ax.axhline(0, color="#999999", lw=0.8)
ax.plot(np.log10(H[m]), S[m] - F(H[m]), color=BLUE, lw=1.1, label=r"exact $\Sigma(H)$, $H=6K\leq 10^9$")
RIOS = {10: -216.893, 11: -257.727}
ax.plot(list(RIOS), [D / S2 ** 2 - F(10.0 ** k) for k, D in RIOS.items()], "s", ms=3.5, color=ORANGE,
        label="Rios [R, Table 1]")
ax.set_xlabel(r"$\log_{10} H$"); ax.set_ylabel(r"$\Sigma(H) - $ formula (3.1)")
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "img" / "sigma_residual.pdf"); fig.savefig(HERE / "img" / "sigma_residual.png", dpi=200)
print("ok")

# ---- Fig. 3 (v1): Sigma(H) = leading term + second-order part, and the residual
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.5))
lead = -np.log(H[m] / 6) ** 2 / (4 * S2)
ax = axs[0]
ax.plot(np.log10(H[m]), lead, color="#888888", lw=1.1, ls="--", label=r"leading term $-(\log H')^2/(4\mathfrak{S}_2)$")
ax.plot(np.log10(H[m]), F(H[m]), color=ORANGE, lw=1.2, label=r"$+\,b\log H'+c$, formula (3.1)")
k = np.unique(np.linspace(0, m.sum() - 1, 25).astype(int))
ax.plot(np.log10(H[m])[k], S[m][k], "o", ms=2.6, color=INK, label=r"exact $\Sigma(H)$")
ax.set_xlabel(r"$\log_{10} H$"); ax.set_ylabel(r"$\Sigma(H)$")
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=6.5, frameon=False, loc="lower left")
ax.set_title("(a) leading and second-order terms", fontsize=9)
ax = axs[1]
ax.axhline(0, color="#999999", lw=0.8)
ax.plot(np.log10(H[m]), S[m] - F(H[m]), color=BLUE, lw=1.0, label=r"exact, $H=6K\leq10^9$")
ax.plot(list(RIOS), [D / S2 ** 2 - F(10.0 ** k) for k, D in RIOS.items()], "s", ms=3.5, color=ORANGE,
        label="Rios [R, Table 1]")
ax.set_xlabel(r"$\log_{10} H$"); ax.set_ylabel("residual")
ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=7, frameon=False)
ax.set_title(r"(b) $\Sigma(H)-$ formula (3.1)", fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "img" / "sigma_terms.pdf"); fig.savefig(HERE / "img" / "sigma_terms.png", dpi=200)
print("ok v1")
