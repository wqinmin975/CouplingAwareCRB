"""
b7_sca_convergence.py — SCA 离网精修的定点收敛诊断（方案 B7）

四个面板：
  (a) 收敛轨迹：目标值与 max|Δp| 随迭代下降（定点判据）
  (b) 吸引域：初值在 τ 上偏移 δ 格时，SCA 收敛到真值附近的比例与最终误差
  (c) tol 敏感性：迭代次数 vs 最终参数误差
  (d) 收敛后参数 RMSE 与 NMSE 随 SNR 变化

诚实前提：非凸目标只能保证到**一阶稳定点**。面板 (b) 就是为了量化"多大的初值
偏差才会掉出正确吸引域"，不能宣称全局最优。
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.fill_swap import ls_on_support  # noqa: E402
from algorithms.sca_refine import (SCARefiner, default_u_grid,  # noqa: E402
                                   nmse_y)
from b1_admm_convergence import G, M, N, Nr, build_op  # noqa: E402
from core.atoms import path_atom  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")

UG = default_u_grid(G)
TOL = 1e-5
BASE = [(3, 5, 3), (9, 2, 2), (12, 13, 6)]
OFFS = [(0.42, 0.34), (-0.38, 0.30), (0.47, 0.38)]
AOFF = [0.05, -0.04, 0.02]
AMPS = [2.0 + 0.6j, 1.6 - 0.4j, 1.1 + 0.3j]


def true_paths():
    """离网真值：τ = m + off，ν = n + off'，φ = u_g + 小偏差。"""
    paths, S = [], []
    for (m, n, gi), (ot, on), ao, amp in zip(BASE, OFFS, AOFF, AMPS):
        paths.append(dict(tau=m + ot, nu=n + on, phi=UG[gi] + ao,
                          theta=0.0, g=amp))
        S.append((m, n))
    return paths, S


def synth(paths, snr_db=20.0, seed=1):
    """用真实原子（不是字典原子）合成观测，再加噪——物理真值。"""
    y0 = sum(p["g"] * path_atom(p["tau"], p["nu"], p["phi"], p["theta"],
                                Nr, 1, M, N)[0] for p in paths)
    rng = np.random.default_rng(seed)
    sig = np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr_db / 20.0)
    y = y0 + sig / np.sqrt(2) * (rng.standard_normal(y0.shape)
                                 + 1j * rng.standard_normal(y0.shape))
    return y0, y, float(sig)


def grid_init(op, y, S):
    xb, res = ls_on_support(op, S, y)
    xg = np.zeros((G, M, N), dtype=complex)
    for i, (m, n) in enumerate(S):
        xg[:, m, n] = xb[i]
    return xg, float(res)


def run_sca(op, y, xg, S, tol=TOL, max_iter=80):
    r = SCARefiner(op, u_grid=UG, dims=("tau", "nu", "phi"), tol=tol,
                   max_iter=max_iter)
    return r.fit(y, xg, S, nt=1)


def param_errs(params, truth):
    e = np.array([[abs(p["tau"] - q["tau"]), abs(p["nu"] - q["nu"]),
                   abs(p["phi"] - q["phi"])] for p, q in zip(params, truth)])
    return e


def panel_a(op, y, xg, S):
    out = run_sca(op, y, xg, S)
    return dict(obj=[float(v) for v in out["hist"]["obj"]],
                dparam=[float(v) for v in out["hist"]["dparam"]],
                n_iter=int(out["n_iter"]), obj_final=float(out["obj"]),
                params=[dict(tau=p["tau"], nu=p["nu"], phi=p["phi"],
                             g=[p["g"].real, p["g"].imag]) for p in out["params"]],
                nmse=nmse_y(out["y_hat"], synth(true_paths()[0], 20.0, 1)[0]))


def panel_b(op, y, xg, S, deltas):
    truth, _ = true_paths()
    rows = []
    for d in deltas:
        shift = int(np.round(d))
        Sd = [(int(np.clip(m + shift, 0, M - 1)), n) for m, n in S]
        xd = np.zeros_like(xg)
        for i, (m, n) in enumerate(S):
            xd[:, Sd[i][0], n] = xg[:, m, n]
        out = run_sca(op, y, xd, Sd)
        e = param_errs(out["params"], truth)
        rows.append(dict(delta=float(d), err_tau_mean=float(np.mean(e[:, 0])),
                         err_tau_max=float(np.max(e[:, 0])),
                         success=float(np.mean(e[:, 0] < 0.08)),
                         n_iter=int(out["n_iter"]), obj=float(out["obj"])))
    return rows


def panel_c(op, y, xg, S, tols):
    truth, _ = true_paths()
    rows = []
    for t in tols:
        out = run_sca(op, y, xg, S, tol=t, max_iter=200)
        e = param_errs(out["params"], truth)
        rows.append(dict(tol=float(t), n_iter=int(out["n_iter"]),
                         obj=float(out["obj"]), err_mean=float(np.mean(e)))
                         )
    return rows


def panel_d(op, snrs, mc=8):
    truth, S = true_paths()
    rows = []
    for snr in snrs:
        for sd in range(mc):
            y0, y, _ = synth(truth, snr, 100 + sd)
            xg, _ = grid_init(op, y, S)
            out = run_sca(op, y, xg, S)
            e = param_errs(out["params"], truth)
            rows.append(dict(snr=snr, seed=sd, nmse=nmse_y(out["y_hat"], y0),
                             rmse_tau=float(np.sqrt(np.mean(e[:, 0] ** 2))),
                             rmse_nu=float(np.sqrt(np.mean(e[:, 1] ** 2))),
                             rmse_phi=float(np.sqrt(np.mean(e[:, 2] ** 2))),
                             n_iter=int(out["n_iter"])))
    return rows


def make_figure(a, b_rows, c_rows, d_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotstyle import apply
    apply()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    obj = np.array(a["obj"])
    dp = np.array(a["dparam"])
    ax[0, 0].semilogy(np.arange(obj.size), obj, "o-", color="C0",
                      label="objective ||y - y_hat||^2")
    ax2 = ax[0, 0].twinx()
    ax2.semilogy(np.arange(dp.size), dp, "s--", color="C1",
                 label="max |dp| (fixed-point gap)")
    ax2.set_ylabel("max |dp|", color="C1")
    ax2.tick_params(axis="y", colors="C1")
    ax[0, 0].set_xlabel("SCA iteration")
    ax[0, 0].set_ylabel("objective")
    ax[0, 0].set_title("(a) Convergence to a fixed point")
    h1, l1 = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[0, 0].legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")

    d = [r["delta"] for r in b_rows]
    axb = ax[0, 1]
    axb.plot(d, [r["err_tau_mean"] for r in b_rows], "o-", color="C3",
             label="mean |tau error| after SCA")
    axb.set_xlabel("initial offset delta (grid cells)")
    axb.set_ylabel("mean |tau error|", color="C3")
    axb.tick_params(axis="y", colors="C3")
    axc = axb.twinx()
    axc.plot(d, [r["success"] for r in b_rows], "s--", color="C2",
             label="success rate (|err|<0.08)")
    axc.set_ylabel("success rate", color="C2")
    axc.tick_params(axis="y", colors="C2")
    axb.set_title("(b) Basin of attraction")
    h1, l1 = axb.get_legend_handles_labels()
    h2, l2 = axc.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")

    t = [r["tol"] for r in c_rows]
    ax[1, 0].loglog(t, [r["n_iter"] for r in c_rows], "o-", label="iterations")
    ax[1, 0].loglog(t, [max(r["err_mean"], 1e-9) for r in c_rows], "s--",
                    label="mean param error")
    ax[1, 0].set_xlabel("tolerance")
    ax[1, 0].set_title("(c) Tolerance vs iterations / accuracy")
    ax[1, 0].legend(fontsize=8)

    snr = sorted({r["snr"] for r in d_rows})
    agg = {}
    for r in d_rows:
        agg.setdefault(r["snr"], []).append((r["rmse_tau"], r["rmse_nu"],
                                             r["rmse_phi"], r["nmse"]))
    v = np.array([np.mean(agg[k], axis=0) for k in snr])
    ax[1, 1].semilogy(snr, v[:, 0], "o-", label="RMSE tau")
    ax[1, 1].semilogy(snr, v[:, 1], "s--", label="RMSE nu")
    ax[1, 1].semilogy(snr, v[:, 2], "^-.", label="RMSE phi")
    ax[1, 1].semilogy(snr, v[:, 3], "d:", label="NMSE (y)")
    ax[1, 1].set_xlabel("SNR (dB)")
    ax[1, 1].set_title("(d) Post-SCA accuracy vs SNR")
    ax[1, 1].legend(fontsize=8)

    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "b7_sca_convergence.png"), dpi=160)
    plt.close(fig)


def main():
    os.makedirs(OUT_DATA, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)
    op = build_op()
    paths, S = true_paths()
    y0, y, sig = synth(paths, 20.0, 1)
    xg, res_grid = grid_init(op, y, S)

    a = panel_a(op, y, xg, S)
    b_rows = panel_b(op, y, xg, S, deltas=[0.0, 0.3, 0.6, 1.0, 1.3])
    c_rows = panel_c(op, y, xg, S, tols=[1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
    d_rows = panel_d(op, [0, 5, 10, 15, 20, 25], mc=8)

    with open(os.path.join(OUT_DATA, "b7_sca.json"), "w") as f:
        json.dump(dict(scene=dict(S=S, snr=20.0, sigma=sig,
                                  grid_ls_residual=res_grid),
                       convergence=a, basin=b_rows, tol_sweep=c_rows,
                       snr_sweep=d_rows), f, indent=1)

    print("== (a) SCA 收敛 ==")
    for i, (o, dp_) in enumerate(zip(a["obj"], a["dparam"])):
        print(f"  it{i:2d} obj={o:.4g} max|dp|={dp_:.2e}")
    print(f"  最终 NMSE(y) = {a['nmse']:.2e}")
    print("\n== (b) 吸引域 ==")
    for r in b_rows:
        print(f"  delta={r['delta']:.2f} err_tau_mean={r['err_tau_mean']:.4f} "
              f"success={r['success']:.2f} iters={r['n_iter']}")
    print("\n== (c) tol 敏感性 ==")
    for r in c_rows:
        print(f"  tol={r['tol']:.0e} iters={r['n_iter']:3d} err={r['err_mean']:.5f}")
    print("\n== (d) SNR 扫描 ==")
    agg = {}
    for r in d_rows:
        agg.setdefault(r["snr"], []).append((r["rmse_tau"], r["rmse_nu"],
                                             r["rmse_phi"], r["nmse"]))
    for s in sorted(agg):
        v = np.mean(agg[s], axis=0)
        print(f"  SNR={s:3d}: rmse_tau={v[0]:.4f} rmse_nu={v[1]:.4f} "
              f"rmse_phi={v[2]:.4f} nmse={v[3]:.2e}")

    make_figure(a, b_rows, c_rows, d_rows)


if __name__ == "__main__":
    main()
