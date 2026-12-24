"""
b6_support_repair.py — fill-swap 支撑修复的实证（对应方案 B6 / Level-2）

四个面板：
  (a) 残差台阶：一次典型运行中 add/swap 的残差单调下降轨迹
  (b) F1 vs SNR：ADMM 单独 vs ADMM+fill-swap，两种 λ 设置（正常 / 20× 欠拟合）
  (c) penalty 敏感性：接受门槛 k（penalty = k*sigma^2*G）对修复后 F1 的影响
  (d) 未建模多径抢占：真值 P=10、ADMM 只给出约 5 个支撑槽时的弱目标检测率
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.admm_implicit import BlockSparseADMM, generate_scene  # noqa: E402
from algorithms.fill_swap import FillSwap, support_f1  # noqa: E402
from b1_admm_convergence import (G, M, N, Nr, build_op, noisy,  # noqa: E402
                                universal_threshold)

OUT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "out", "data")
OUT_FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "out", "fig")
SIG = 11
PENALTY_K = 4.0          # 推荐值：penalty = 4 * sigma^2 * G


def run_once(op, x0, snr, lam_mult, seed, verbose=False):
    rng = np.random.default_rng(seed)
    y, sig = noisy(op.A(x0), snr, rng)
    lam = lam_mult * universal_threshold(sig, G * M * N)
    admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
    xh, ah = admm.fit(y)
    S = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xh, axis=0) > 1e-3)]
    fs = FillSwap(op, penalty=PENALTY_K * sig ** 2 * G, max_add=10, max_swap=6,
                  verbose=False)
    xr, fh = fs.fit(y, S)
    return dict(y=y, sig=sig, x_admm=xh, x_rep=xr,
                f1_admm=support_f1(xh, x0), f1_rep=support_f1(xr, x0),
                n_admm=len(S), n_rep=len(fs.support),
                res_init=fh["residual"][0], res_final=fs.residual,
                hist=fh)


def track_steps(op, x0, snr=10, lam_mult=20, seed=100):
    r = run_once(op, x0, snr, lam_mult, seed)
    hist = r["hist"]
    return dict(residual=[float(v) for v in hist["residual"]],
                action=list(hist["action"]), support=list(hist["support"]))


def f1_vs_snr(op, x0, snrs, lam_mult, seeds=(1, 2, 3)):
    rows = []
    for snr in snrs:
        for sd in seeds:
            r = run_once(op, x0, snr, lam_mult, 100 + sd)
            rows.append(dict(snr=snr, lam_mult=lam_mult, seed=sd,
                             f1_admm=r["f1_admm"], f1_rep=r["f1_rep"],
                             n_admm=r["n_admm"], n_rep=r["n_rep"],
                             res_init=r["res_init"], res_final=r["res_final"]))
    return rows


def penalty_sweep(op, x0, ks=(2, 3, 4, 5, 6, 8, 12), snr=10):
    rows = []
    rng = np.random.default_rng(100)
    y, sig = noisy(op.A(x0), snr, rng)
    lam = 20 * universal_threshold(sig, G * M * N)
    admm = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
    xh, _ = admm.fit(y)
    S = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xh, axis=0) > 1e-3)]
    for k in ks:
        fs = FillSwap(op, penalty=k * sig ** 2 * G, max_add=10, max_swap=6,
                      verbose=False)
        xr, _ = fs.fit(y, S)
        rows.append(dict(k=k, n_support=len(fs.support),
                         f1=support_f1(xr, x0),
                         res=float(fs.residual)))
    return rows


def table8_like(op10, x0_10, snrs, lam_mult=8, seeds=(1, 2)):
    """真值 P=10、算法支撑槽约 5 个：弱目标（功率最低 5 条）检测率。

    support_f1 之外，另算弱路径（g 最小的 5 条）的检测率，模拟原文表 8 中
    "多径抢占稀疏槽导致弱目标检测概率与 SNR 脱钩"的现象。
    """
    truth = np.linalg.norm(x0_10, axis=0)
    nz = np.flatnonzero(truth.ravel() > 1e-9)          # 只从真实存在的路径里挑
    order = nz[np.argsort(truth.ravel()[nz])]
    weak_idx = [tuple(map(int, np.unravel_index(i, truth.shape))) for i in order[:5]]
    rows = []
    for snr in snrs:
        for sd in seeds:
            rng = np.random.default_rng(100 + sd)
            y, sig = noisy(op10.A(x0_10), snr, rng)
            lam = lam_mult * universal_threshold(sig, G * M * N)
            admm = BlockSparseADMM(op10, lam=lam, rho=1.0, max_iter=800, tol=1e-9)
            xh, _ = admm.fit(y)
            S = [tuple(map(int, p)) for p in np.argwhere(np.linalg.norm(xh, axis=0) > 1e-3)]
            fs = FillSwap(op10, penalty=PENALTY_K * sig ** 2 * G, max_add=12,
                          max_swap=8, verbose=False)
            xr, _ = fs.fit(y, S)

            # 变体：硬性限制支撑槽数为 5（模拟原文 "算法预设 P=5"）
            if len(S) > 5:
                mag = np.array([np.linalg.norm(xh[:, p[0], p[1]]) for p in S])
                Scap = [S[i] for i in np.argsort(mag)[::-1][:5]]
            else:
                Scap = list(S)
            fsc = FillSwap(op10, penalty=PENALTY_K * sig ** 2 * G, max_add=12,
                           max_swap=8, verbose=False)
            xcap, _ = fsc.fit(y, Scap)

            def hit(x):
                return float(np.mean([tuple(map(int, p)) in
                                      [tuple(map(int, q)) for q in
                                       np.argwhere(np.linalg.norm(x, axis=0) > 1e-3)]
                                      for p in weak_idx]))

            def hit_support(Sset):
                return float(np.mean([tuple(map(int, p)) in
                                      [tuple(map(int, q)) for q in Sset]
                                      for p in weak_idx]))
            rows.append(dict(snr=snr, seed=sd, n_admm=len(S), n_rep=len(fs.support),
                             f1_admm=support_f1(xh, x0_10), f1_rep=support_f1(xr, x0_10),
                             weak_hit_admm=hit(xh), weak_hit_rep=hit(xr),
                             n_cap=len(Scap), f1_cap=support_f1(xcap, x0_10),
                             weak_hit_cap=hit(xcap),
                             weak_hit_cap_raw=hit_support(Scap)))
    return rows


def make_figure(steps, rows_a, rows_b, rows_pen, rows_t8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotstyle import apply
    apply()

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    # (a) 残差台阶
    r = np.array(steps["residual"])
    ax[0, 0].plot(np.arange(r.size), r, "o-", lw=2, ms=6)
    for i in range(1, r.size):
        ax[0, 0].annotate(steps["action"][i], (i, r[i]),
                          textcoords="offset points", xytext=(4, 8), fontsize=8)
    ax[0, 0].set_yscale("log")
    ax[0, 0].set_xlabel("fill-swap iteration")
    ax[0, 0].set_ylabel("residual ||r||")
    ax[0, 0].set_title("(a) Monotone residual ladder (ADMM lam x20)")

    # (b) F1 vs SNR
    for rows, tag, mk in ((rows_a, r"ADMM ($\lambda$ nominal)", "o"),
                          (rows_b, r"ADMM ($\lambda\times20$)", "s")):
        agg = {}
        for row in rows:
            agg.setdefault(row["snr"], []).append((row["f1_admm"], row["f1_rep"]))
        snr = sorted(agg)
        a = np.array([np.mean(agg[k], axis=0) for k in snr])
        ax[0, 1].plot(snr, a[:, 0], mk + "--", mfc="none", label=tag + " only")
        ax[0, 1].plot(snr, a[:, 1], mk + "-", label=tag + " + fill-swap")
    ax[0, 1].set_xlabel("SNR (dB)")
    ax[0, 1].set_ylabel("support F1")
    ax[0, 1].set_ylim(-0.02, 1.05)
    ax[0, 1].set_title("(b) Support recovery: repair rescues under-fit")
    ax[0, 1].legend(fontsize=8, loc="lower right")

    # (c) penalty 敏感性
    k = [row["k"] for row in rows_pen]
    f1 = [row["f1"] for row in rows_pen]
    ns = [row["n_support"] for row in rows_pen]
    ax[1, 0].plot(k, f1, "o-", color="C0", label="support F1")
    ax[1, 0].axvline(PENALTY_K, color="k", ls=":", lw=1.2)
    ax[1, 0].set_xlabel("penalty coefficient k  (penalty = k * sigma^2 * G)")
    ax[1, 0].set_ylabel("support F1")
    ax[1, 0].set_title("(c) Acceptance-threshold sensitivity")
    ax[1, 0].set_ylim(0.85, 1.05)
    axb = ax[1, 0].twinx()
    axb.step(k, ns, "s--", color="C1", where="mid", label="|S| recovered")
    axb.set_ylabel("|S| (recovered blocks)", color="C1")
    axb.tick_params(axis="y", colors="C1")
    h1, l1 = ax[1, 0].get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    ax[1, 0].legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")

    # (d) 表 8 型
    agg = {}
    for row in rows_t8:
        agg.setdefault(row["snr"], []).append(
            (row["weak_hit_admm"], row["weak_hit_cap_raw"], row["weak_hit_rep"]))
    snr = sorted(agg)
    a = np.array([np.mean(agg[k2], axis=0) for k2 in snr])
    ax[1, 1].plot(snr, a[:, 0], "o--", mfc="none", label="ADMM (over-regularised)")
    ax[1, 1].plot(snr, a[:, 1], "^--", mfc="none", color="C1", lw=2, ms=9,
                  zorder=5, label="ADMM + hard cap P=5 (unrepaired)")
    ax[1, 1].plot(snr, a[:, 2], "s-", mfc="none", color="C2", lw=1.5,
                  label="+ fill-swap")
    ax[1, 1].set_xlabel("SNR (dB)")
    ax[1, 1].set_ylabel("weak-path hit rate (5 weakest)")
    ax[1, 1].set_ylim(-0.05, 1.12)
    ax[1, 1].set_title("(d) Weak-target detection vs SNR (10 true paths)")
    ax[1, 1].legend(fontsize=8, loc="lower right")

    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    fig.tight_layout()
    _p = os.path.join(OUT_FIG, "b6_support_repair.png")
    fig.savefig(_p, dpi=160)
    fig.savefig(_p[:-4] + ".pdf")
    plt.close(fig)


def main():
    os.makedirs(OUT_DATA, exist_ok=True)
    os.makedirs(OUT_FIG, exist_ok=True)

    op = build_op(theta_grid=None)
    x0 = generate_scene(G, M, N, P=6, seed=3)
    snrs = [-5, 0, 5, 10, 15]

    steps = track_steps(op, x0)
    rows_a = f1_vs_snr(op, x0, snrs, lam_mult=3.0)
    rows_b = f1_vs_snr(op, x0, snrs, lam_mult=20.0)
    rows_pen = penalty_sweep(op, x0)

    # (d) 真值 10 条多径，网格放大到 20x20 以容纳
    from algorithms.admm_implicit import ImplicitDictOperator, make_leakage_kernel
    from core.geometry import steering_u
    from b1_admm_convergence import orthogonal_u_grid
    h10 = make_leakage_kernel(20, 20)
    op10 = ImplicitDictOperator(h10, steering_u(orthogonal_u_grid(G), Nr))
    x0_10 = generate_scene(G, 20, 20, P=10, seed=7)

    rows_t8 = table8_like(op10, x0_10, [-5, 0, 5, 10, 15])

    with open(os.path.join(OUT_DATA, "b6_support_repair.json"), "w") as f:
        json.dump(dict(penalty_k=PENALTY_K, steps=steps,
                       f1_vs_snr_lam3=rows_a, f1_vs_snr_lam20=rows_b,
                       penalty_sweep=rows_pen, table8=rows_t8), f, indent=1)

    make_figure(steps, rows_a, rows_b, rows_pen, rows_t8)

    import csv
    with open(os.path.join(OUT_DATA, "b6_f1_vs_snr.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_a[0].keys()))
        w.writeheader()
        w.writerows(rows_a + rows_b)
    with open(os.path.join(OUT_DATA, "b6_table8.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_t8[0].keys()))
        w.writeheader()
        w.writerows(rows_t8)

    # 打印摘要
    print("== (a) 残差台阶 (lam x20, SNR=10) ==")
    for i, (a, s, r) in enumerate(zip(steps["action"], steps["support"],
                                      steps["residual"])):
        print(f"  step{i:2d} {a:12s} |S|={s:2d} res={r:.4f}")
    print("\n== (b) F1: ADMM vs +fill-swap ==")
    for tag, rows in (("lam x3", rows_a), ("lam x20", rows_b)):
        agg = {}
        for r in rows:
            agg.setdefault(r["snr"], []).append((r["f1_admm"], r["f1_rep"]))
        for snr in sorted(agg):
            v = np.array(agg[snr]).mean(axis=0)
            print(f"  {tag:8s} SNR={snr:3d}: F1 {v[0]:.3f} -> {v[1]:.3f}")
    print("\n== (c) penalty 敏感性 ==")
    for r in rows_pen:
        print(f"  k={r['k']:4.1f} |S|={r['n_support']:2d} F1={r['f1']:.3f} res={r['res']:.3f}")
    print("\n== (d) 表8 型：P_true=10 ==")
    agg = {}
    for r in rows_t8:
        agg.setdefault(r["snr"], []).append((r["n_admm"], r["f1_admm"],
                                             r["weak_hit_admm"], r["weak_hit_rep"],
                                             r["n_rep"], r["f1_cap"],
                                             r["weak_hit_cap"], r["weak_hit_cap_raw"]))
    for snr in sorted(agg):
        v = np.array(agg[snr]).mean(axis=0)
        print(f"  SNR={snr:3d}: |S|={v[0]:.1f} F1={v[1]:.3f} "
              f"weak_hit {v[2]:.2f} -> {v[3]:.2f} (|S|rep={v[4]:.1f}) | "
              f"cap5: raw={v[7]:.2f} -> F1={v[5]:.3f} weak_hit={v[6]:.2f}")


if __name__ == "__main__":
    main()
