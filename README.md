[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24834929.svg)](https://doi.org/10.5281/zenodo.24834929)

# The second-order term in the variance of twin-prime counts in short windows

Mykhailo Melnyk — Version 1, December 2026.

**Formal derivation, not a proof.** Under a uniform Hardy–Littlewood conjecture the variance of the number of
twin-prime pairs in a window of length H is controlled by the singular-series sum

Σ(H) = Σ_{h≤H} (1 − h/H)(r(h) − 1),  r(h) = 𝔖({0, 2, h, h+2}) / 𝔖₂².

The note gives a formal derivation of

Σ(H) = −(log H′)²/(4𝔖₂) + b log H′ + c + o(1),  H′ = H/6,
b = −(2γ − 1 + log 24π)/(2𝔖₂) = −1.6954991,  c = −3.0425276,

checks it against exact values of Σ(H) up to H = 10⁹ and published values up to 10¹¹ (nothing fitted),
compares it with the empirical formula of Rios, and with all twin pairs below 10¹⁰.

## Files

| file | what |
|---|---|
| `Melnyk_twin_variance_v1.pdf` | the note (version 1) |
| `twin_variance_note.tex` | LaTeX source; build with `tectonic twin_variance_note.tex` |
| `check_numbers.py` → `check_numbers.txt` | recomputes every number in the note and checks that it occurs in the `.tex` |
| `make_figs.py` | the figures in `img/` |
| `code/sigma.py` | exact Σ(H) and the constants |
| `code/sigma_seg.py` | segmented computation of Σ(6K) up to H = 10⁹ (`python code/sigma_seg.py 166666667 5000000 1500`, ≈3 min) |
| `code/make_twins.py` | the list of the 27.4 million twin pairs below 10¹⁰ (`python code/make_twins.py`, ≈3 min; writes `data/twin_pairs_1e10.npy`, ≈220 MB, not included) |
| `code/d4_data.py` | Var/E on twin pairs below 10¹⁰, from the list made by `code/make_twins.py` |
| `data/sigma_seg_K166666667.txt` | exact Σ(H) on the grid H = 6K ≤ 10⁹ |
| `data/d4_results.json` | Var/E of twin-pair counts, both ranges |
| `twin_variance_code_v1.zip` | the code archive of the Zenodo record: `check_numbers.py`, `make_figs.py`, `code/`, `data/`, `twin_variance_note.tex`, `LICENSE` and a short README |
| `LICENSE`, `LICENSE-text` | licenses: MIT for the code, CC BY 4.0 for the paper |

Reproduce: `pip install numpy mpmath matplotlib`, then `python check_numbers.py > check_numbers.txt`;
the last lines must read `ALL NUMBERS AND TABLE ROWS FOUND IN TEX`. The check of quotations from the cited
papers is skipped here, because the papers themselves are not redistributed (see the DOIs in the note).

## Use of AI

The idea and the direction of this work are the author's, including the question of the second-order term.
The author led the work: he set the tasks and chose the directions for the autonomous runs of the assistant,
selected the results, decided what goes into the note, and checked all of the work. Following these tasks,
an AI assistant (Claude, Anthropic) carried out the derivation, wrote the code, carried out the numerical
checks and drafted the text; the derivation was also checked by a separate AI reviewer, which recomputed
each step with independent code. Details: section "Use of AI tools" of the note.

## How to cite

Melnyk, M. (2026). The second-order term in the variance of twin-prime counts in short windows:
a formal derivation and numerical checks (Version v1). Zenodo. https://doi.org/10.5281/zenodo.24834930

## License

Code: MIT ([LICENSE](LICENSE)). Paper (TeX and PDF): CC BY 4.0 ([LICENSE-text](LICENSE-text)).
