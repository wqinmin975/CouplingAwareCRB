# Coupling-Aware CRB and Implicit-Dictionary Sparse Recovery for OTFS-ISAC

Simulation code and data for the paper **“Coupling-Aware CRB and Implicit-Dictionary Sparse
Recovery for OTFS-ISAC”** (IEEE Communications Letters, submitted).

The repository contains two things:

1. **A coupled Cramér–Rao bound (CRB) for single-station OTFS-ISAC.** A strong scatterer and
   a weak target that fall into the same delay–Doppler–angle cell are coupled through the
   Fisher information matrix (FIM). The weak path's marginal information is the Schur
   complement `S_W = F_22 - F_12^T F_11^{-1} F_12`, evaluated in real-valued form
   `S_W = (2/sigma^2) R_2^T R_2` with `R_2 = J2 - Q1 Q1^T J2` from the economy QR factor
   `J1 = Q1 R1`, which stays positive semidefinite when the strong block is nearly singular
   (`cond(J1) = 577`, `cond(F22) = 3.4e3` on the reported geometry; the QR complement and the
   direct inverse of `F` agree to `2e-6` at `0.05` grid step and `1e-9` away from coincidence).
   The coupling factor `kappa_i = [S_W^{-1}]_ii / [F_22^{-1}]_ii` is a variance ratio and is
   proved amplitude-free at fixed relative phase (`F^0` still depends on `dphi`); it depends on
   geometry and phase, with a zero-phase `kappa=1.1` crossing at `0.86` angular grid step for
   the six-parameter set, `0.69` for the constrained monostatic five (`ut=ur`) and `1.74` for
   the estimator's five (`Nt=1`); the worst of 36 phases moves the six-parameter crossing to
   `0.99` step.
2. **An implicit-dictionary recovery pipeline** that never forms the `G x M x N` dictionary:
   block-sparse ADMM with closed-form updates, a monotone fill–swap support repair, and a
   safeguarded quadratic-interpolation off-grid refinement with step cap and backtracking
   (no majorisation or stationary-point claim; the file keeps the historical name
   `sca_refine.py`). It runs at `M=N=256` (`K=1,048,576`, `Nobs=524,288`) in `5.6 s` for seven
   ADMM iterations plus `1.6 s` of refinement, at `769 MiB` peak resident memory, where the
   explicit dictionary would need `8.0 TiB`.
   **It does not validate the bound.** Its support unit is a DD cell with one continuous offset
   and one gain per beam, so two paths sharing a cell and a bearing collapse into one atom
   (`exp/b17_incell_pair.py`: 15 atoms, one in the true cell, observation NMSE `3.8e-6`, and a
   single-atom ML residual 60x the noise variance). Tightness is established by the
   phase-matched local ML fit in `exp/a7_crb_mc.py`, whose parameter set matches the CRB.

All numbers and figures in the paper are produced by this code; `out/data/` holds the raw
CSV/JSON results and `out/fig/` the figures.

## Repository layout

```
├── run_all.sh                  # one-command reproduction (13 stages)
├── requirements.txt
├── core/
│   ├── geometry.py             # steering vectors, Dirichlet kernel and derivatives
│   ├── atoms.py                # single-path atom and derivatives wrt geometry
│   ├── fim.py                  # joint FIM, projection-form Schur complement, kappa
│   └── measured.py             # helpers for measured/parameter-replay data
├── algorithms/
│   ├── admm_implicit.py        # implicit operator A/A^H and block-sparse ADMM
│   ├── fill_swap.py            # greedy support repair (add/swap), one FFT per candidate set
│   └── sca_refine.py           # safeguarded quadratic-interpolation off-grid refinement (legacy name)
├── exp/                        # experiment scripts (a1 ... b16) and plotting scripts
├── tests/test_core.py          # unit assertions (FIM / operator / ADMM / CRB / fill-swap / SCA)
├── utils/plotstyle.py          # shared plotting style (vector PDF output)
├── out/
│   ├── data/                   # CSV/JSON/NPZ data behind every table and figure
│   └── fig/                    # figures
└── paper/                      # LaTeX source of the manuscript (main.tex, IEEEtran.cls)
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

bash run_all.sh            # full run, about 10-12 minutes on one CPU core
bash run_all.sh --quick    # unit tests + A1 + B4, about 30 seconds
```

Dependencies: `numpy`, `scipy`, `matplotlib`, `mpmath` (tested with Python 3.12, NumPy 2.x,
SciPy 1.x, Matplotlib 3.x). No GPU is required. `MPLBACKEND=Agg` is set by the script.

`run_all.sh` runs the unit assertions first and stops on failure; every experiment writes its
results to `out/data/` and regenerates its figure in `out/fig/`. Random seeds are fixed.

## What each experiment produces

| Script | Result |
|---|---|
| `exp/a1_fim_selfcheck.py` | analytic FIM vs central-difference FIM (relative error `1e-8`) |
| `exp/a2_kappa_scan.py` | `kappa` vs angular separation, thresholds, scale invariance (historical geometry `M=32, N=8`) |
| `exp/a12_fig1_final.py` | final Fig. 1 data on one geometry (`M=N=8`): `dtau` sweep, three parameter sets, 36-phase envelope |
| `exp/replot_fig1_v4.py` | final Fig. 1 (two panels) redrawn from `a12` data via PGF/LaTeX (Type 1 fonts) |
| `exp/a7_crb_mc.py` | CRB tightness at fixed gain phase: `rho_D = 6.0-15.0`, `rho_J = 1.1-6.8`, ratio `2.2-5.5 <= sqrt(kappa_max)=7.9`; per-parameter `kappa_i` (`tau: 62.2`, others `1.95`), 60/60 fits at every SNR, `rho_J` IQR `[0.78,1.20]` at 20 dB |
| `exp/a8_phase_scan.py`, `a9_ut_ur.py`, `a10_kappa_estimand.py` | relative-phase envelope; cost of estimating `u_t`; parameter-set dependence |
| `exp/a11_rank_threshold_sensitivity.py` | `1e-9` rank cut: `lambda_min(S_W)/lambda_max(F22)` from `4e-35` to `5e-7`; `rho=1e-9` boundary at `0.037` grid step raw and `0.018` after diagonal normalisation of `F22`; QR-Schur vs direct inverse `2e-6` at `0.05` step, `1e-9` elsewhere; `cond(J_R1)=577`, `cond(F22)=3.4e3` |
| `exp/b1_admm_convergence.py`, `b2_optimality_check.py`, `b4_operator_equivalence.py` | ADMM convergence, agreement with FISTA, operator integrity |
| `exp/b6_support_repair.py` | fill–swap residual ladder, support F1, penalty sensitivity |
| `exp/b7_sca_convergence.py`, `b8_error_decomposition.py` | off-grid refinement success diagnostics (no basin-size guarantee), error decomposition (observation NMSE `0.658` to `4.3e-6`) |
| `exp/b10_baselines.py`, `b11_nomp.py`, `b12_medium.py` | grid and continuous-domain baselines, `M=N=64` run, scaling |
| `exp/replot_fig1_cl.py` | CL Fig. 1 (kappa vs angular separation, phase envelope) redrawn from archived data via PGF/LaTeX (Type 1 fonts) |
| `exp/b13_multipath.py`, `b13b_pairwise_diag.py` | `P>2` pairwise-superposition test; baseline definition, `P=3/4/5` trend, `kappa` over the same three parameters |
| `exp/b17_incell_pair.py` | core scenario inside the pipeline's model class: atoms returned, merged gain, single-atom residual |
| `exp/b18_fullscale.py` | `M=N=128` and `256` runs: time, NMSE, peak RSS, explicit-dictionary size |
| `exp/b14_blind.py`, `b15_replay.py`, `b16_measured.py` | blind threshold, parameter replay, parametric measured-channel replay |

## Key numbers (from `out/data/`)

| Quantity | Value |
|---|---|
| Zero-phase `kappa=1.1` crossing, 6p / 5p mono / 5p `Nt=1` | 0.86 / 0.69 / 1.74 grid steps |
| Worst-phase crossing (36 phases), 6p | 0.99 grid step |
| `kappa_max` at the core geometry (`du=0`, `dtau=0.25`) | 62.2 at `tau` (others 1.95), `sqrt = 7.9` |
| Decoupled CRB optimism in normalised RMSE, `Nt=Nr=4`, fixed phase | 6.0–15.0x |
| Joint CRB optimism in normalised RMSE, same run | 1.1–6.8x; ratio 2.2–5.5 |
| Weak cluster, exact/pairwise, `Delta=0.5` step | `P=3`: 18–33, `P=4`: 101–2370, `P=5`: 786–1.6e5 |
| Weak cluster, `Delta>=1` cell | <= 1.21 |
| Core-scenario pipeline | 1 atom in the true cell, NMSE 3.8e-6 |
| Off-grid NMSE (grid to refinement, 25 dB) | 0.658 to 4.3e-6 |
| Blind chain | `F1=1.0` at 0 dB, `F1=0` at -5 dB |
| Peak RSS / explicit dict, `M=N=64` (`K=65,536`) | 120 MiB / 34 GB |
| Peak RSS / explicit dict, `M=N=256` (`K=1,048,576`) | 769 MiB / 8.0 TiB (8.8 TB) |

## Data and reproducibility notes

- The full benchmark is deterministic: every random source is seeded explicitly, and every
  table entry is emitted by its script as CSV/JSON under `out/data/`.
- The CRB-tightness Monte-Carlo (`a7`) and baseline timings (`b10`) are archived from the
  original run; the plotting scripts `exp/replot_vector.py` redraw the vector figures from
  the archived data rather than re-running the Monte-Carlo.
- `exp/b15_replay.py` is a harness that runs the pipeline on a measured per-path parameter
  table; `exp/b16_measured.py` exercises it on a parametric mmWave channel. No measured OTFS
  I/Q dataset is redistributed here.

## Citation

```bibtex
@misc{wang2026couplingaware,
  title  = {Coupling-Aware {CRB} and Implicit-Dictionary Sparse Recovery for {OTFS-ISAC}},
  author = {Wang, Qinmin and Wang, Zixin and Han, Liang and Pei, Fenggui and Lin, Jingyu},
  year   = {2026},
  note   = {Simulation code and data},
  howpublished = {\url{https://github.com/wqinmin975/CouplingAwareCRB}}
}
```

## License

Code and data are released under the MIT License; see `LICENSE`.