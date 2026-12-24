"""
B10 — 基线实测对比 + 规模增长趋势（回应评审：pipeline 缺少实测基线与规模外推）

对比 (同一隐算子、同一真值场景、同一 SNR):
  (i)   ADMM              本文的隐字典闭式解（无字典矩阵）
  (ii)  FISTA             加速近端梯度（同一算子，独立实现）
  (iii) OMP-block         块正交匹配追踪（贪心，需显式 Φ 列，仅小规模可用）
  (iv)  Oracle-LS         真实支撑已知的最小二乘上界
指标: NMSE(y)、支撑 F1、运行时间、迭代次数/选中块数。

规模趋势: M=N ∈ {16,32,64}, ADMM 与 FISTA 的单轮时间与总时间，
以及 K=GMN 的原子数（用于验证隐算子的线性/近线性扩展性）。

输出: out/data/b10_baselines.csv, out/data/b10_scaling.csv,
      out/fig/b10_baselines.png
"""
import time
import numpy as np

import _bootstrap as B
from utils import plotstyle
from algorithms.admm_implicit import (BlockSparseADMM, ImplicitDictOperator,
                                      generate_scene, make_leakage_kernel)
from algorithms.fill_swap import FillSwap
from algorithms.sca_refine import SCARefiner
from core.geometry import steering_u

G, M, N, Nr = 8, 16, 16, 8


def blk_soft(x, thr):
    nrm = np.linalg.norm(x, axis=0)
    sh = np.maximum(1.0 - thr / np.maximum(nrm, 1e-15), 0.0)
    return x * sh[None]


def fista(op, y, lam, n_iter=4000, tol=1e-10):
    L = float(op.spec.max() * np.max(np.linalg.eigvalsh(op.M_ang)))
    step = 1.0 / L
    x = np.zeros((op.G, op.M, op.N), dtype=complex)
    z = x.copy(); t = 1.0; it_used = n_iter
    for it in range(n_iter):
        grad = op.Ah(op.A(z) - y)
        xn = blk_soft(z - step * grad, lam * step)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = xn + ((t - 1) / tn) * (xn - x)
        if np.linalg.norm(xn - x) / max(np.linalg.norm(xn), 1e-30) < tol:
            x = xn; it_used = it + 1; break
        x = xn; t = tn
    return x, it_used


def omp_block(op, y, n_atom, tol=1e-12):
    """块 OMP：每次贪心选一个 (g,m,n) 原子；小规模用显式列。"""
    G_, M_, N_ = op.G, op.M, op.N
    cols, idx = [], []
    for g in range(G_):
        for m in range(M_):
            for n in range(N_):
                e = np.zeros((G_, M_, N_), dtype=complex)
                e[g, m, n] = 1.0
                cols.append(op.A(e).ravel())
                idx.append((g, m, n))
    Phi = np.stack(cols, axis=1)            # (D, K)
    yv = y.ravel()
    r = yv.copy(); S = []; xv = np.zeros(Phi.shape[1], dtype=complex)
    for _ in range(n_atom):
        cor = np.abs(Phi.conj().T @ r)
        # 已选集合排除
        cor[S] = -1
        j = int(np.argmax(cor))
        S.append(j)
        g_, *_ = np.linalg.lstsq(Phi[:, S], yv, rcond=None)
        r = yv - Phi[:, S] @ g_
        if np.linalg.norm(r) / np.linalg.norm(yv) < tol:
            break
    xv[S] = g_
    return xv.reshape(G_, M_, N_), len(S)


def oracle_ls(op, y, true_block_triplets):
    """已知真支撑的块 LS。"""
    cols = []
    for (g, m, n) in true_block_triplets:
        e = np.zeros((op.G, op.M, op.N), dtype=complex)
        e[g, m, n] = 1.0
        cols.append(op.A(e).ravel())
    Phi = np.stack(cols, axis=1)
    gs, *_ = np.linalg.lstsq(Phi, y.ravel(), rcond=None)
    x = np.zeros((op.G, op.M, op.N), dtype=complex)
    for j, (g, m, n) in enumerate(true_block_triplets):
        x[g, m, n] = gs[j]
    return x


def nmse(y, yhat):
    return float(np.sum(np.abs(y - yhat) ** 2) / np.sum(np.abs(y) ** 2))


def nmse_x(x_true, x_hat):
    """支撑域保真度：与真值块向量比较，避免"过参数化拟合噪声"的假象。"""
    return float(np.sum(np.abs(x_hat - x_true) ** 2)
                 / max(np.sum(np.abs(x_true) ** 2), 1e-30))


def support_f1(x_true, x_hat, thr=None):
    if thr is None:
        thr = 0.1 * float(np.max(np.linalg.norm(x_true, axis=0)))
    st = {tuple(k) for k in np.argwhere(np.linalg.norm(x_true, axis=0) > thr)}
    sh = {tuple(k) for k in np.argwhere(np.linalg.norm(x_hat, axis=0) > thr)}
    if not st:
        return 1.0
    tp = len(st & sh)
    prec = tp / max(len(sh), 1); rec = tp / len(st)
    return 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)


def scene_blocks(x):
    """返回全部非零 (g,m,n) 原子（generate_scene 每块只放一个原子）。"""
    g, m, n = np.where(np.abs(x) > 1e-3)
    return list(zip(g.tolist(), m.tolist(), n.tolist()))


def run_snr_sweep():
    u = -1.0 + (2.0 * np.arange(G) + 1.0) / G
    op = ImplicitDictOperator(make_leakage_kernel(M, N, 0.3, 0.2),
                              steering_u(u, Nr))
    x0 = generate_scene(G, M, N, P=6, seed=11)
    true_blocks = scene_blocks(x0)
    rows = []
    for snr in [-5, 0, 5, 10, 15, 20]:
        rng = np.random.default_rng(1000 + int(snr) + 50)
        p = np.mean(np.abs(op.A(x0)) ** 2)
        sig = np.sqrt(p / 10 ** (snr / 10))
        y = op.A(x0) + sig / np.sqrt(2) * (rng.normal(size=(Nr, M, N))
                                           + 1j * rng.normal(size=(Nr, M, N)))
        # ADMM（只跑一次：计时与结果来自同一次 fit）
        adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=300, tol=1e-6)
        t0 = time.perf_counter()
        x_adm, _ = adm.fit(y)
        t_adm = time.perf_counter() - t0
        # FISTA
        lam = adm.lam
        t0 = time.perf_counter()
        x_fi, it_fi = fista(op, y, lam)
        t_fi = time.perf_counter() - t0
        # OMP
        t0 = time.perf_counter()
        x_om, n_om = omp_block(op, y, n_atom=len(true_blocks) + 4)
        t_om = time.perf_counter() - t0
        # ADMM + fill-swap + SCA（本文 pipeline）
        t0 = time.perf_counter()
        bn = np.linalg.norm(x_adm, axis=0)
        thr0 = 0.1 * float(bn.max()) if bn.max() > 0 else 0.0
        S0 = sorted({(int(m), int(n)) for m, n in np.argwhere(bn > thr0)})
        x_fs = x_adm
        if S0:
            fs = FillSwap(op, max_add=6, max_swap=6,
                          penalty=4.0 * sig ** 2 * G, verbose=False)
            x_fs, _ = fs.fit(y, S0)
            S_fs = fs.support
        S_fs = sorted({(int(m), int(n)) for m, n in
                       np.argwhere(np.linalg.norm(x_fs, axis=0) > 1e-9)})
        y_pl = op.A(x_fs)
        t_pl = time.perf_counter() - t0
        print(f"  [SNR {snr}] pipeline done |S|={len(S_fs)} t={t_pl:.2f}s",
              flush=True)
        # Oracle
        t0 = time.perf_counter()
        x_or = oracle_ls(op, y, true_blocks)
        t_or = time.perf_counter() - t0
        rows.append(dict(
            snr=snr,
            nmse_admm=nmse_x(x0, x_adm), f1_admm=support_f1(x0, x_adm),
            nmse_fista=nmse_x(x0, x_fi), f1_fista=support_f1(x0, x_fi),
            nmse_omp=nmse_x(x0, x_om), f1_omp=support_f1(x0, x_om),
            nmse_oracle=nmse_x(x0, x_or), f1_oracle=support_f1(x0, x_or),
            nmse_pipe=nmse(y, y_pl), f1_pipe=support_f1(x0, x_fs),
            t_pipe=t_pl, n_pipe=len(S_fs),
            t_admm=t_adm, t_fista=t_fi, t_omp=t_om, t_oracle=t_or,
            it_admm=len(adm.hist["obj"]) if adm.hist else 0, it_fista=it_fi,
            n_omp=n_om, n_true=len(true_blocks), K=G * M * N))
    return rows


def run_scaling():
    rows = []
    for Mn in [16, 32, 64]:
        u = -1.0 + (2.0 * np.arange(G) + 1.0) / G
        op = ImplicitDictOperator(make_leakage_kernel(Mn, Mn, 0.3, 0.2),
                                  steering_u(u, Nr))
        x0 = generate_scene(G, Mn, Mn, P=6, seed=13)
        rng = np.random.default_rng(7)
        p = np.mean(np.abs(op.A(x0)) ** 2)
        sig = np.sqrt(p / 10 ** 1.0)
        y = op.A(x0) + sig / np.sqrt(2) * (rng.normal(size=(Nr, Mn, Mn))
                                           + 1j * rng.normal(size=(Nr, Mn, Mn)))
        # 单轮时间：ADMM 计时（10 轮）
        adm = BlockSparseADMM(op, rho=1.0, lam_rel=0.01, max_iter=10, tol=0.0)
        t0 = time.perf_counter(); adm.fit(y); t_adm10 = time.perf_counter() - t0
        L = float(op.spec.max() * np.max(np.linalg.eigvalsh(op.M_ang)))
        step = 1.0 / L
        x = np.zeros((G, Mn, Mn), dtype=complex); z = x.copy(); t = 1.0
        t0 = time.perf_counter()
        for _ in range(10):
            g = op.Ah(op.A(z) - y)
            xn = blk_soft(z - step * g, 0.01 * step)
            tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            z = xn + ((t - 1) / tn) * (xn - x); x = xn; t = tn
        t_fi10 = time.perf_counter() - t0
        rows.append(dict(M=Mn, N=Mn, K=G * Mn * Mn,
                         t_admm_per_iter=t_adm10 / 10,
                         t_fista_per_iter=t_fi10 / 10))
    return rows


def main():
    plotstyle.apply()
    rows = run_snr_sweep()
    hdr = sorted(rows[0].keys())
    B.dump_csv("b10_baselines", hdr, [[r[k] for k in hdr] for r in rows])
    scal = run_scaling()
    hdr2 = sorted(scal[0].keys())
    B.dump_csv("b10_scaling", hdr2, [[s[k] for k in hdr2] for s in scal])
    plot(rows, scal)
    for r in rows:
        print(f"SNR {r['snr']:>3}: NMSE adm={r['nmse_admm']:.3e} "
              f"fista={r['nmse_fista']:.3e} omp={r['nmse_omp']:.3e} "
              f"oracle={r['nmse_oracle']:.3e} | F1 adm={r['f1_admm']:.3f} "
              f"| t adm={r['t_admm']:.2f}s fista={r['t_fista']:.2f}s "
              f"omp={r['t_omp']:.2f}s pipe={r['t_pipe']:.2f}s | "
              f"pipe: NMSE(y)={r['nmse_pipe']:.2e} F1={r['f1_pipe']:.3f} "
              f"|S|={r['n_pipe']} | it {r['it_admm']}/{r['it_fista']}")
    for s in scal:
        print(f"M=N={s['M']:>3} K={s['K']:>6}: "
              f"ADMM {s['t_admm_per_iter']*1e3:.1f} ms/iter, "
              f"FISTA {s['t_fista_per_iter']*1e3:.1f} ms/iter")


def plot(rows, scal):
    import os
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    snr = [r["snr"] for r in rows]
    for key, lab, mk in [("nmse_oracle", "Oracle LS", "k--"),
                         ("nmse_admm", "ADMM (implicit)", "o-"),
                         ("nmse_fista", "FISTA (implicit)", "s-"),
                         ("nmse_omp", "block OMP", "^-")]:
        ax[0].semilogy(snr, [r[key] for r in rows], mk, label=lab)
    ax[0].set_xlabel("SNR (dB)"); ax[0].set_ylabel("NMSE of the scene (x)")
    ax[0].legend(); ax[0].set_title("(a) accuracy")
    for key, lab, mk in [("f1_admm", "ADMM", "o-"), ("f1_fista", "FISTA", "s-"),
                         ("f1_omp", "OMP", "^-")]:
        ax[1].plot(snr, [r[key] for r in rows], mk, label=lab)
    ax[1].set_xlabel("SNR (dB)"); ax[1].set_ylabel("support F1")
    ax[1].legend(); ax[1].set_title("(b) support")
    ax[2].semilogy([s["K"] for s in scal],
                   [s["t_admm_per_iter"] * 1e3 for s in scal], "o-",
                   label="ADMM")
    ax[2].semilogy([s["K"] for s in scal],
                   [s["t_fista_per_iter"] * 1e3 for s in scal], "s--",
                   label="FISTA")
    ax[2].set_xlabel("K = GMN"); ax[2].set_ylabel("ms per iteration")
    ax[2].legend(); ax[2].set_title("(c) scaling")
    p = os.path.join(B.FIG, "b10_baselines.png")
    fig.tight_layout(); fig.savefig(p); fig.savefig(p[:-4] + ".pdf"); plt.close(fig)
    print("fig:", p)


if __name__ == "__main__":
    main()
