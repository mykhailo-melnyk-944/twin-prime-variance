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
| `code/d4_data.py` | Var/E on twin pairs below 10¹⁰ (needs the list of twin pairs in `data/figury/`, not included: 27.4 million pairs) |
| `data/sigma_seg_K166666667.txt` | exact Σ(H) on the grid H = 6K ≤ 10⁹ |
| `data/d4_results.json` | Var/E of twin-pair counts, both ranges |

Reproduce: `pip install numpy mpmath matplotlib`, then `python check_numbers.py > check_numbers.txt`;
the last lines must read `ALL NUMBERS AND TABLE ROWS FOUND IN TEX`. The check of quotations from the cited
papers is skipped here, because the papers themselves are not redistributed (see the DOIs in the note).

## Use of AI

The idea of this work is the author's, including the question of the second-order term; the author set the
tasks, selected the results and checked the work. The derivation, the code and the numerical checks were
carried out with an AI assistant (Claude, Anthropic), and the derivation was also checked by a separate AI
reviewer. No specialist in analytic number theory has checked the derivation. Details: section
"Use of AI tools" of the note.

## License

Text, figures, code and data: [CC BY 4.0](LICENSE).
