"""
B1/B3 — ADMM 收敛诊断与 rho 鲁棒性（方案 §二 B1/B3）

产出：
  (1) 目标/原始残差/对偶残差/支撑数 的收敛曲线（单场景）
  (2) rho 网格扫描：达到 1e-4 相对精度所需迭代数（对应原文"对 rho 不敏感"）
  (3) NMSE vs SNR（多 seed 中位数）
输出：out/data/b1_*.csv、out/fig/b1_*.png
"""

import time

import numpy as np

import _bootstrap as B
from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator,
                                      generate_scene, make_leakage_kernel)
from core.geometry import steering_u

G, M, N, Nr = 8, 16, 16, 8


def orthogonal_u_grid(G):
    """u=sin(theta) 上的 G 点等间隔网格（G<=Nr 时导向矢量正交 -> 条件数 1）。

    这是"网格匹配"工作点：A^HA 逐频点对角，ADMM 无噪声放大。
    实际系统角度离网时用随机网格，条件数会变差——这正是需要报告的东西。
    """
    return -1.0 + (2.0 * np.arange(G) + 1.0) / G


def build_op(theta_grid=None, seed=11, orthogonal=True):
    if theta_grid is None:
        theta_grid = (orthogonal_u_grid(G) if orthogonal
                      else np.random.default_rng(seed).uniform(-1, 1, G))
    return ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                                steering_u(theta_grid, Nr))


def noisy(y0, snr_db, rng):
    p = np.mean(np.abs(y0) ** 2)
    sigma2 = p / 10 ** (snr_db / 10.0)
    n = np.sqrt(sigma2 / 2) * (rng.normal(size=y0.shape)
                               + 1j * rng.normal(size=y0.shape))
    return y0 + n, float(np.sqrt(sigma2))


LAM_SCALE = 3.0        # 与通用阈值相乘的标定因子（扫描后取 3，见 out/data）


def universal_threshold(sigma, K, scale=None):
    """通用阈值尺度的 lam = sigma * sqrt(2 ln K)，与原文式一致。"""
    scale = LAM_SCALE if scale is None else scale
    return scale * sigma * np.sqrt(2.0 * np.log(max(K, 2)))


def convergence_curve(op, x0, snr_db=5.0, rho=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y, sigma = noisy(op.A(x0), snr_db, rng)
    lam = universal_threshold(sigma, G * M * N)
    solver = BlockSparseADMM(op, lam=lam, rho=rho, max_iter=600,
                             tol=1e-10)
    t0 = time.time()
    xh, h = solver.fit(y)
    dt = time.time() - t0
    return xh, h, solver, dt


def rho_sweep(op, x0, snr_db=5.0, seed=0):
    rng = np.random.default_rng(seed)
    y, sigma = noisy(op.A(x0), snr_db, rng)
    lam = universal_threshold(sigma, G * M * N)
    rows = []
    for rho in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        s = BlockSparseADMM(op, lam=lam, rho=rho, max_iter=800, tol=1e-10)
        xh, h = s.fit(y)
        # 达到相对目标变化 1e-4 所需迭代
        it_1e4 = len(h["obj"])
        for k in range(6, len(h["obj"])):
            if abs(h["obj"][k] - h["obj"][k - 1]) / max(abs(h["obj"][k]), 1e-30) < 1e-4:
                it_1e4 = k + 1
                break
        rows.append([rho, it_1e4, h["obj"][-1], s.nmse(xh, x0)])
    B.dump_csv("b1_rho_sweep",
               ["rho", "iters_to_1e4", "final_obj", "nmse"], rows)
    return rows


def nmse_vs_snr(op, x0, snrs=(-5, 0, 5, 10, 15, 20), seeds=range(8)):
    rows = []
    for snr in snrs:
        vals = []
        for sd in seeds:
            rng = np.random.default_rng(100 + sd)
            y, sigma = noisy(op.A(x0), snr, rng)
            lam = universal_threshold(sigma, G * M * N)
            s = BlockSparseADMM(op, lam=lam, rho=1.0, max_iter=600, tol=1e-9)
            xh, _ = s.fit(y)
            vals.append(s.nmse(xh, x0))
        rows.append([snr, float(np.median(vals)), float(np.percentile(vals, 90))])
        print(f"[B1] SNR={snr:3d} dB  NMSE_med={rows[-1][1]:.4f} "
              f"(P90={rows[-1][2]:.4f})")
    B.dump_csv("b1_nmse_vs_snr", ["snr_dB", "nmse_median", "nmse_p90"], rows)
    return rows


def plot(h, rho_rows, snr_rows):
    try:
        from utils.plotstyle import apply, savefig
        import matplotlib.pyplot as plt
        apply()
        fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.6))
        it = np.arange(1, len(h["obj"]) + 1)
        ax[0, 0].semilogy(it, np.abs(h["obj"]), label="objective")
        ax[0, 0].set_xlabel("iteration"); ax[0, 0].set_ylabel("$f(x_k)$")
        ax[0, 0].set_title("(a) objective")
        ax[0, 1].semilogy(it, h["res_primal"], label="primal")
        ax[0, 1].semilogy(it, h["res_dual"], "--", label="dual")
        ax[0, 1].set_xlabel("iteration"); ax[0, 1].set_ylabel("residual")
        ax[0, 1].legend(); ax[0, 1].set_title("(b) ADMM residuals")
        ax[1, 0].plot(it, h["nnz"])
        ax[1, 0].set_xlabel("iteration"); ax[1, 0].set_ylabel("# active blocks")
        ax[1, 0].set_title("(c) support cardinality")

        rhos = [r[0] for r in rho_rows]; its = [r[1] for r in rho_rows]
        ax[1, 1].loglog(rhos, its, "o-")
        ax[1, 1].set_xlabel(r"$\rho$"); ax[1, 1].set_ylabel("iters to $10^{-4}$")
        ax[1, 1].set_title(r"(d) $\rho$ sensitivity")
        savefig(fig, B.FIG + "/b1_admm_convergence.png")

        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        snr = [r[0] for r in snr_rows]
        ax.semilogy(snr, [r[1] for r in snr_rows], "o-", label="median")
        ax.semilogy(snr, [r[2] for r in snr_rows], "s--", label="P90")
        ax.set_xlabel("SNR [dB]"); ax.set_ylabel("NMSE")
        ax.legend(); savefig(fig, B.FIG + "/b1_nmse_vs_snr.png")
    except Exception as e:
        print(f"[B1] 绘图跳过：{e}")


def main():
    op = build_op()
    x0 = generate_scene(G, M, N, P=6, seed=3)
    print(f"[B1] G={G} M={N} Nr={Nr}, scene P=6, lam_rel=0.05")

    xh, h, s, dt = convergence_curve(op, x0)
    print(f"[B1] converge: iters={s.iters} time={dt:.2f}s "
          f"obj {h['obj'][0]:.4f} -> {h['obj'][-1]:.4f} "
          f"NMSE={s.nmse(xh, x0):.4f}")
    print(f"[B1] 单调性检查：obj 是否单调下降 = "
          f"{all(np.diff(h['obj']) <= 1e-9 * abs(h['obj'][0]) + 1e-12)}")

    print("[B1] rho 扫描 ...")
    rho_rows = rho_sweep(op, x0)
    for r in rho_rows:
        print(f"     rho={r[0]:6.2f}  iters={r[1]:4d}  obj={r[2]:.4f} "
              f"nmse={r[3]:.4f}")
    conv = [r for r in rho_rows if r[1] < 800]
    objs = [r[2] for r in conv]
    its = [r[1] for r in conv]
    print(f"[B1] rho 鲁棒性：rho in [{min(r[0] for r in conv):g},"
          f"{max(r[0] for r in conv):g}] 均收敛，obj 最大相对差 "
          f"{(max(objs)-min(objs))/max(objs):.1e}，迭代数范围 "
          f"{min(its)}~{max(its)}")

    print("[B1] NMSE vs SNR ...")
    snr_rows = nmse_vs_snr(op, x0)
    plot(h, rho_rows, snr_rows)
    print("[B1] done")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
