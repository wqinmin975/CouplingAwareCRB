"""
b8_error_decomposition.py — 误差分解：网格量化 / 支撑 / 角度离网（方案 B8）

分层（固定真支撑，隔离单一因素）：
  L0  网格参数（tau=m, nu=n, phi=u_g）        —— 网格量化误差
  L1  + SCA(tau,nu)                            —— 时延/多普勒离网误差被消掉
  L2  + SCA(tau,nu,phi)  仅 1 轮               —— 角度离网的部分改善
  L3  + SCA(tau,nu,phi) 收敛                   —— 全部离网误差
  O   oracle：真参数 + 闭式增益                —— 仅剩噪声（下界）

另加一条现实链路（不固定支撑）：
  ADMM（网格解） → fill-swap 支撑修复 → SCA 精修
用于说明"支撑错误 + 离网失配"两类误差在使用真实算法时如何叠加。
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.admm_implicit import BlockSparseADMM  # noqa: E402
from algorithms.fill_swap import FillSwap, ls_on_support, support_f1  # noqa: E402
from algorithms.sca_refine import (SCARefiner, default_u_grid, rebuild,  # noqa: E402
                                   nmse_y, profile_cost)
from b1_admm_convergence import (G, M, N, Nr, build_op, noisy,  # noqa: E402
                                universal_threshold)
from b7_sca_convergence import (TOL, grid_init, param_errs, run_sca,  # noqa: E402
                                synth, true_paths)
from core.atoms import path_atom  # noqa: E402

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")
UG = default_u_grid(G)


def grid_params(xg, S):
    p = []
    for (m, n) in S:
        gi = int(np.argmax(np.abs(xg[:, m, n])))
        p.append(dict(tau=float(m), nu=float(n), phi=float(UG[gi]),
                      theta=0.0, g=complex(xg[gi, m, n])))
    return p


def refit_gain(params, y, nr, nt, M, N, others=None):
    """给定几何参数，闭式重估增益（块坐标，其它块做残差扣除）。"""
    out = []
    y_hat = rebuild(params, nr, nt, M, N) if others is None else others
    for b, p in enumerate(params):
        mu = path_atom(p["tau"], p["nu"], p["phi"], p["theta"], nr, nt, M, N)
        mu = mu[0] if nt == 1 else mu
        r = y - (y_hat - p["g"] * mu)
        mu2 = float(np.sum(np.abs(mu) ** 2))
        q = dict(p)
        q["g"] = complex(np.sum(np.conj(mu) * r) / mu2) if mu2 > 0 else 0j
        out.append(q)
        y_hat = rebuild(out + params[b + 1:], nr, nt, M, N)
    return rebuild(out, nr, nt, M, N), out


def level_nmse(y0, y, truth, S, xg, op):
    rows = []
    # L0 网格参数
    p0 = grid_params(xg, S)
    yh, p0 = refit_gain(p0, y, Nr, 1, M, N)
    rows.append(dict(layer="L0 grid", nmse=nmse_y(yh, y0),
                     err=param_errs(p0, truth).mean(axis=0).tolist()))
    # L1 SCA 只修 (tau,nu)
    r = SCARefiner(op, u_grid=UG, dims=("tau", "nu"), tol=TOL, max_iter=80)
    o1 = r.fit(y, xg, S, nt=1)
    rows.append(dict(layer="L1 +SCA(tau,nu)", nmse=nmse_y(o1["y_hat"], y0),
                     err=param_errs(o1["params"], truth).mean(axis=0).tolist(),
                     n_iter=int(o1["n_iter"])))
    # L2 一轮全参（含 phi）
    r2 = SCARefiner(op, u_grid=UG, dims=("tau", "nu", "phi"), tol=0.0,
                    max_iter=1)
    o2 = r2.fit(y, xg, S, nt=1)
    rows.append(dict(layer="L2 single sweep", nmse=nmse_y(o2["y_hat"], y0),
                     err=param_errs(o2["params"], truth).mean(axis=0).tolist(),
                     n_iter=int(o2["n_iter"])))
    # L3 收敛
    o3 = run_sca(op, y, xg, S)
    rows.append(dict(layer="L3 +SCA converged", nmse=nmse_y(o3["y_hat"], y0),
                     err=param_errs(o3["params"], truth).mean(axis=0).tolist(),
                     n_iter=int(o3["n_iter"])))
    # O oracle（真参数 + 闭式增益）
    po = [dict(q) for q in truth]
    yh_o, _ = refit_gain(po, y, Nr, 1, M, N)
    rows.append(dict(layer="O oracle params", nmse=nmse_y(yh_o, y0),
                     err=[0.0, 0.0, 0.0]))
    return rows, dict(o3=o3, o1=o1, p0=p0)


def half_offgrid_scene():
    """半离网：真值偏移恰好等于字典泄漏核 (delta=0.3, eps=0.2)。

    这样 op.A(x_true) 与流形原子完全一致（模型无失配），ADMM 能精确恢复支撑，
    但网格参数 (m,n) 与真实 (m+0.3, n+0.2) 仍有 0.3/0.2 的系统偏差——
    这正是"字典吸收了离网偏移，但仍需 SCA 把真实参数读回来"的场景。
    """
    base = [(2, 3, 1), (6, 9, 5), (11, 4, 2), (9, 13, 6)]
    amps = [2.0, 1.7 - 0.5j, 1.3 + 0.4j, 0.9 + 0.2j]
    truth, S, x = [], [], np.zeros((G, M, N), dtype=complex)
    for (m, n, gi), amp in zip(base, amps):
        truth.append(dict(tau=m + 0.3, nu=n + 0.2, phi=float(UG[gi]),
                          theta=0.0, g=amp))
        S.append((m, n))
        x[gi, m, n] = amp
    return truth, S, x


def real_chain(op, y, y0, truth, S_true, snr, lam_mult=6.0, seed=101):
    rng = np.random.default_rng(seed)
    sig = np.sqrt(np.mean(np.abs(y0) ** 2)) / 10 ** (snr / 20.0)
    lam = lam_mult * universal_threshold(sig, G * M * N)
    admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
    xa, _ = admm.fit(y)
    Sa = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xa, axis=0) > 1e-3)]
    fs = FillSwap(op, penalty=4 * sig ** 2 * G, max_add=12, max_swap=8,
                  verbose=False)
    xr, _ = fs.fit(y, Sa)
    Sr = [tuple(map(int, p)) for p in fs.support]

    # 现实链路的四个层级
    rows = [dict(layer="ADMM only", n_support=len(Sa),
                 f1=support_f1(xa, _true_x(S_true, truth)), nmse=_nmse_from_x(op, xa, y0))]
    rows.append(dict(layer="+fill-swap", n_support=len(Sr),
                     f1=support_f1(xr, _true_x(S_true, truth)), nmse=_nmse_from_x(op, xr, y0)))
    o = run_sca(op, y, xr, Sr, tol=TOL, max_iter=80)
    rows.append(dict(layer="+SCA", n_support=len(Sr),
                     f1=support_f1(xr, _true_x(S_true, truth)),
                     nmse=nmse_y(o["y_hat"], y0), n_iter=int(o["n_iter"])))
    return rows


def _true_x(S_true, truth):
    """把真参数写成一个稀疏 (G,M,N)（只为 support_f1 的"真支撑"判据）。"""
    x = np.zeros((G, M, N), dtype=complex)
    for (m, n), p in zip(S_true, truth):
        gi = int(np.argmin(np.abs(UG - p["phi"])))
        x[gi, m, n] = p["g"]
    return x


def _nmse_from_x(op, x, y0):
    return nmse_y(op.A(x), y0)


def make_figure(levels, snr_rows, chain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotstyle import apply
    apply()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (a) 分层 NMSE
    names = [r["layer"] for r in levels]
    vals = [r["nmse"] for r in levels]
    cols = ["C7", "C0", "C1", "C2", "C3"]
    ax[0, 0].bar(range(len(vals)), vals, color=cols[:len(vals)])
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xticks(range(len(names)))
    ax[0, 0].set_xticklabels(names, rotation=18, fontsize=8)
    ax[0, 0].set_ylabel("NMSE (observation domain)")
    ax[0, 0].set_title("(a) Error decomposition along the pipeline")
    for i, v in enumerate(vals):
        ax[0, 0].text(i, v * 1.3, f"{v:.1e}", ha="center", fontsize=8)

    # (b) 参数误差分解
    lab = ["tau", "nu", "phi"]
    w = 0.25
    for k, name in enumerate(lab):
        ax[0, 1].bar(np.arange(len(levels) - 1) + k * w,
                     [r["err"][k] for r in levels[:-1]], width=w, label=name)
    ax[0, 1].set_xticks(np.arange(len(levels) - 1) + w)
    ax[0, 1].set_xticklabels([r["layer"] for r in levels[:-1]], rotation=18,
                             fontsize=8)
    ax[0, 1].set_ylabel("mean absolute parameter error")
    ax[0, 1].set_title("(b) Parameter error by layer")
    ax[0, 1].legend(fontsize=8)

    # (c) NMSE vs SNR：网格平台 vs SCA
    snr = [r["snr"] for r in snr_rows]
    ax[1, 0].semilogy(snr, [r["nmse_grid"] for r in snr_rows], "o--",
                      mfc="none", color="C7", label="L0 grid (quantisation floor)")
    ax[1, 0].semilogy(snr, [r["nmse_sca"] for r in snr_rows], "s-", color="C2",
                      label="L3 after SCA")
    ax[1, 0].set_xlabel("SNR (dB)")
    ax[1, 0].set_ylabel("NMSE")
    ax[1, 0].set_title("(c) Off-grid floor: SNR alone cannot fix it")
    ax[1, 0].legend(fontsize=8)

    # (d) 现实链路
    cl = [r["layer"] for r in chain]
    ax[1, 1].bar(np.arange(len(cl)) - 0.2, [r["nmse"] for r in chain], width=0.4,
                 label="NMSE", color="C0")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_ylim(1e-6, 1e-1)
    for i, r in enumerate(chain):
        ax[1, 1].text(i - 0.2, r["nmse"] * 1.5, f"{r['nmse']:.1e}",
                      ha="center", fontsize=8)
    axr = ax[1, 1].twinx()
    axr.plot(np.arange(len(cl)), [r["f1"] for r in chain], "o-", color="C3",
             label="support F1")
    axr.set_ylim(0, 1.05)
    axr.set_ylabel("support F1", color="C3")
    axr.tick_params(axis="y", colors="C3")
    ax[1, 1].set_xticks(np.arange(len(cl)))
    ax[1, 1].set_xticklabels(cl, rotation=12, fontsize=9)
    ax[1, 1].set_ylabel("NMSE")
    ax[1, 1].set_title("(d) Real chain: ADMM -> fill-swap -> SCA")
    h1, l1 = ax[1, 1].get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax[1, 1].legend(h1 + h2, l1 + l2, fontsize=8)

    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _p = os.path.join(OUT_FIG, "b8_error_decomposition.png")
    fig.savefig(_p, dpi=160)
    fig.savefig(_p[:-4] + ".pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT_DATA, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)
    op = build_op()
    truth, S = true_paths()
    y0, y, sig = synth(truth, 20.0, 1)
    xg, res_grid = grid_init(op, y, S)

    levels, _ = level_nmse(y0, y, truth, S, xg, op)
    print("== 分层误差（真支撑，SNR=20dB）==")
    for r in levels:
        print(f"  {r['layer']:22s} NMSE={r['nmse']:.2e}  "
              f"err(tau,nu,phi)={np.round(r['err'], 5)}")

    # (c) SNR 分层
    snr_rows = []
    for snr in [0, 5, 10, 15, 20, 25]:
        y0s, ys, _ = synth(truth, snr, 77)
        xgs, _ = grid_init(op, ys, S)
        lv, _ = level_nmse(y0s, ys, truth, S, xgs, op)
        snr_rows.append(dict(snr=snr, nmse_grid=lv[0]["nmse"],
                             nmse_sca=lv[-2]["nmse"]))
    print("\n== NMSE vs SNR ==")
    for r in snr_rows:
        print(f"  SNR={r['snr']:3d}: grid={r['nmse_grid']:.2e} -> SCA={r['nmse_sca']:.2e}")

    # 现实链路：半离网场景（模型无失配，支撑可精确恢复）
    truth_h, S_h, x_h = half_offgrid_scene()
    y0h = op.A(x_h)
    sig_h = np.sqrt(np.mean(np.abs(y0h) ** 2)) / 10 ** (20.0 / 20.0)
    rng = np.random.default_rng(9)
    yh = y0h + sig_h / np.sqrt(2) * (rng.standard_normal(y0h.shape)
                                     + 1j * rng.standard_normal(y0h.shape))
    chain = []
    lam = 6.0 * universal_threshold(sig_h, G * M * N)
    admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
    xa, _ = admm.fit(yh)
    Sa = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xa, axis=0) > 1e-3)]
    chain.append(dict(layer="ADMM only", n_support=len(Sa),
                      f1=support_f1(xa, x_h), nmse=_nmse_from_x(op, xa, y0h)))
    fs = FillSwap(op, penalty=4 * sig_h ** 2 * G, max_add=8, max_swap=6,
                  verbose=False)
    xr, _ = fs.fit(yh, Sa)
    chain.append(dict(layer="+fill-swap", n_support=len(fs.support),
                      f1=support_f1(xr, x_h), nmse=_nmse_from_x(op, xr, y0h)))
    o = run_sca(op, yh, xr, fs.support, tol=TOL, max_iter=80)
    chain.append(dict(layer="+SCA", n_support=len(fs.support),
                      f1=support_f1(xr, x_h), nmse=nmse_y(o["y_hat"], y0h),
                      n_iter=int(o["n_iter"])))
    print("\n== 现实链路（半离网，模型无失配）==")
    print(f"  校验 op.A(x_true) vs 流形合成：NMSE={nmse_y(y0h, rebuild(truth_h, Nr, 1, M, N)):.2e}")
    for r in chain:
        print(f"  {r['layer']:14s} |S|={r['n_support']:2d} F1={r['f1']:.3f} "
              f"NMSE={r['nmse']:.2e}")

    with open(os.path.join(OUT_DATA, "b8_error_decomposition.json"), "w") as f:
        json.dump(dict(levels=levels, snr_sweep=snr_rows, chain=chain,
                       grid_ls_residual=res_grid,
                       half_offgrid_S=S_h), f, indent=1)

    make_figure(levels, snr_rows, chain)


if __name__ == "__main__":
    main()
