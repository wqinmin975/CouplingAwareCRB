"""
b14_blind.py — 盲估计器（非 oracle 初始化）门限曲线

对照两条链路，同一真值、同一算法栈、同一 SNR：
  blind  : ADMM 零初始化 → 阈值支撑 → fill--swap → SCA
  oracle : 已知真支撑上的 LS → SCA（等价于给算法一个完美的初值）
以及纯网格 ADMM（不修支撑、不精修）作为参照。

结论的用途：Fig. 2 的紧致性用的是真值初始化，度量的是"局部有效性"；这里量的是
全局 MSE 的门限——两者之间那条竖直的差距，就是审稿人会问的东西。
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.admm_implicit import BlockSparseADMM  # noqa: E402
from algorithms.fill_swap import FillSwap, ls_on_support, support_f1  # noqa: E402
from algorithms.sca_refine import nmse_y  # noqa: E402
from b1_admm_convergence import G, M, N, Nr, build_op, universal_threshold  # noqa: E402
from b7_sca_convergence import TOL, run_sca  # noqa: E402
from core.atoms import path_atom  # noqa: E402
from b8_error_decomposition import _true_x, half_offgrid_scene  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")

SNRS = (-5, 0, 5, 10, 15, 20)


def run_blind(op, y, y0, truth, S_true, snr, seed=101, lam_mult=6.0):
    rng = np.random.default_rng(seed)
    sig = float(np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr / 20.0))
    lam = lam_mult * universal_threshold(sig, G * M * N)
    admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
    xa, _ = admm.fit(y)
    Sa = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xa, axis=0) > 1e-3)]
    base = dict(admm=nmse_y(op.A(xa), y0), n_support=len(Sa),
                f1_admm=support_f1(xa, _true_x(S_true, truth)))
    if not Sa:
        return dict(base, blind=base["admm"], f1_blind=0.0, n_iter=0)
    fs = FillSwap(op, penalty=4 * sig ** 2 * G, max_add=12, max_swap=8, verbose=False)
    xr, _ = fs.fit(y, Sa)
    Sr = [tuple(map(int, p)) for p in fs.support]
    o = run_sca(op, y, xr, Sr, tol=TOL, max_iter=80)
    return dict(base, blind=nmse_y(o["y_hat"], y0), f1_blind=support_f1(xr, _true_x(S_true, truth)),
                n_iter=int(o["n_iter"]), n_support_final=len(Sr))


def run_oracle(op, y, y0, truth, S_true):
    xo, _ = ls_on_support(op, S_true, y)
    xg = np.zeros((G, M, N), dtype=complex)
    for i, (m, n) in enumerate(S_true):
        xg[:, m, n] = xo[i]
    o = run_sca(op, y, xg, S_true, tol=TOL, max_iter=80)
    return dict(oracle_grid=nmse_y(op.A(xg), y0), oracle=nmse_y(o["y_hat"], y0))


def synth(paths, snr_db=20.0, seed=1):
    y0 = sum(p["g"] * path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                                Nr, 1, M, N)[0] for p in paths)
    rng = np.random.default_rng(seed)
    sig = float(np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr_db / 20.0))
    y = y0 + sig / np.sqrt(2) * (rng.standard_normal(y0.shape)
                                 + 1j * rng.standard_normal(y0.shape))
    return y0, y, sig


def main(mc=6):
    op = build_op()
    truth, S_true, _ = half_offgrid_scene()
    rows = []
    for snr in SNRS:
        agg = []
        for k in range(mc):
            y0, y, sig = synth(truth, snr_db=snr, seed=1000 + k)
            b = run_blind(op, y, y0, truth, S_true, snr, seed=200 + k)
            o = run_oracle(op, y, y0, truth, S_true)
            agg.append(dict(b, **o))
        keys = agg[0].keys()
        med = {k: float(np.median([a[k] for a in agg])) for k in keys}
        med["snr"] = snr
        med["blind_spread"] = float(np.max([a["blind"] for a in agg])
                                    / max(np.min([a["blind"] for a in agg]), 1e-12))
        rows.append(med)
        print(f"[B14] SNR={snr:3d} dB  blind {med['blind']:.2e}  "
              f"oracle {med['oracle']:.2e}  F1 {med['f1_blind']:.3f}  "
              f"support {med['n_support']}")

    os.makedirs(OUT_DATA, exist_ok=True)
    with open(os.path.join(OUT_DATA, "b14_blind.json"), "w") as f:
        json.dump(rows, f, indent=1)
    import csv
    with open(os.path.join(OUT_DATA, "b14_blind.csv"), "w", newline="") as f:
        fn = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)
    _plot(rows)
    print("[B14] done")


def _plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotstyle import apply
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = [r["snr"] for r in rows]
    ax[0].semilogy(x, [r["admm"] for r in rows], "o--", label="grid ADMM only")
    ax[0].semilogy(x, [r["blind"] for r in rows], "s-", label="blind (zero init) $+$ repair $+$ SCA")
    ax[0].semilogy(x, [r["oracle"] for r in rows], "^-", label="oracle support $+$ SCA")
    ax[0].set_xlabel("SNR (dB)")
    ax[0].set_ylabel("observation NMSE")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3)
    ax[1].plot(x, [r["f1_blind"] for r in rows], "s-", label="F1 after repair")
    ax[1].plot(x, [r["f1_admm"] for r in rows], "o--", label="F1 of grid ADMM")
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("support F1")
    ax[1].set_ylim(-0.02, 1.05)
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "b14_blind.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
